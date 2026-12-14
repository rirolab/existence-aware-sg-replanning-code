"""Resident, frame-at-a-time SAM2.1 tracker for one approved robot mask.

The tracker deliberately separates prediction from memory commit. A caller can
inspect or reject a mask without letting that mask contaminate future tracking.
MuggledSAM and torch are imported lazily so config and state-machine tests do
not require the SAM environment.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple

import numpy as np


NormalizedPoint = Tuple[float, float]


def normalize_points(
    points: Optional[Iterable[Sequence[float]]], label: str
) -> Tuple[NormalizedPoint, ...]:
    """Validate normalized xy prompt points."""
    normalized = []
    for point in points or ():
        if len(point) != 2:
            raise ValueError(f"{label} point must contain x and y")
        x, y = (float(value) for value in point)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"{label} point must be normalized to [0, 1]")
        normalized.append((x, y))
    return tuple(normalized)


def normalize_bgr(image: np.ndarray) -> np.ndarray:
    """Validate the OpenCV BGR image expected by MuggledSAM."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("BGR image must have shape HxWx3")
    if image.dtype != np.uint8:
        raise ValueError("BGR image must use uint8 pixels")
    return image


def normalize_mask(mask: np.ndarray, image_shape: Sequence[int]) -> np.ndarray:
    """Return a non-empty boolean HxW mask matching an image."""
    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[2] <= 3:
        mask = mask[:, :, 0]
    if mask.ndim != 2:
        raise ValueError("robot mask must be a 2D image")
    if tuple(mask.shape) != tuple(image_shape[:2]):
        raise ValueError(
            f"robot mask shape {mask.shape} does not match image {tuple(image_shape[:2])}"
        )
    mask = mask.astype(bool, copy=False)
    if not np.any(mask):
        raise ValueError("robot mask must contain foreground pixels")
    return mask


def tensor_scalar(value: Any, default: float = 0.0) -> float:
    """Convert a scalar or tensor-like score to one float."""
    if value is None:
        return float(default)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "numel") and value.numel() == 0:
        return float(default)
    if isinstance(getattr(value, "size", None), (int, np.integer)) and value.size == 0:
        return float(default)
    if hasattr(value, "max"):
        value = value.max()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def logits_to_mask(
    mask_logits: Any,
    image_shape: Sequence[int],
    torch_module: Any,
    threshold: float = 0.0,
) -> np.ndarray:
    """Resize one or more low-resolution logits and return their binary union."""
    if mask_logits.ndim != 4:
        raise ValueError(
            f"expected mask logits with shape BxNxHxW, got {mask_logits.shape}"
        )
    resized = torch_module.nn.functional.interpolate(
        mask_logits.float(),
        size=tuple(image_shape[:2]),
        mode="bilinear",
        align_corners=False,
    )
    return (
        (resized > float(threshold))
        .any(dim=0)
        .any(dim=0)
        .detach()
        .cpu()
        .numpy()
        .astype(bool, copy=False)
    )


@dataclass(frozen=True)
class SeedCandidate:
    """Point-prompt candidate shown to the operator before approval."""

    source_seq: int
    mask: np.ndarray
    positive_points: Tuple[NormalizedPoint, ...]
    negative_points: Tuple[NormalizedPoint, ...]
    inference_ms: float

    @property
    def coverage(self) -> float:
        return float(np.mean(self.mask))


@dataclass
class TrackingPrediction:
    """A mask prediction that has not necessarily entered tracking memory."""

    source_seq: int
    mask: np.ndarray
    object_score: float
    predicted_iou: float
    encode_ms: float
    track_ms: float
    inference_ms: float
    generation: int
    memory_ms: float = 0.0
    committed: bool = False
    _encoded: Any = field(default=None, repr=False)
    _mask_logits: Any = field(default=None, repr=False)
    _pointers: Any = field(default=None, repr=False)
    _object_scores: Any = field(default=None, repr=False)

    @property
    def coverage(self) -> float:
        return float(np.mean(self.mask))

    @property
    def total_ms(self) -> float:
        return float(self.inference_ms + self.memory_ms)


ModelLoader = Callable[[Path, Path, str, str], Tuple[Any, Any]]


def _default_model_loader(
    checkpoint: Path, muggled_root: Path, device: str, dtype_name: str
) -> Tuple[Any, Any]:
    import torch

    package_dir = muggled_root / "muggled_sam"
    if not (package_dir / "__init__.py").is_file():
        raise RuntimeError(f"MuggledSAM package not found under {muggled_root}")
    root_text = str(muggled_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    from muggled_sam.make_sam import make_sam_from_state_dict

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]
    sam_core = make_sam_from_state_dict(checkpoint)
    tracking_model = sam_core.get_tracking_context()
    tracking_model.to(device=device, dtype=dtype)
    tracking_model.eval()
    del sam_core
    return tracking_model, torch


class Sam2OnlineTracker:
    """One-object SAM2.1 tracker with bounded, explicitly committed memory."""

    def __init__(
        self,
        checkpoint: Path | str,
        *,
        muggled_root: Path | str,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_side_length: Optional[int] = 1008,
        use_square_sizing: bool = True,
        memory_size: int = 6,
        mask_threshold: float = 0.0,
        model_loader: Optional[ModelLoader] = None,
    ):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.muggled_root = Path(muggled_root).expanduser().resolve()
        self.device = str(device)
        self.dtype = str(dtype)
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("dtype must be bfloat16, float16, or float32")
        if max_side_length is not None and int(max_side_length) <= 0:
            raise ValueError("max_side_length must be positive")
        if int(memory_size) <= 0:
            raise ValueError("memory_size must be positive")
        self.max_side_length = (
            None if max_side_length is None else int(max_side_length)
        )
        self.use_square_sizing = bool(use_square_sizing)
        self.memory_size = int(memory_size)
        self.mask_threshold = float(mask_threshold)
        self._model_loader = model_loader or _default_model_loader
        self._model = None
        self._torch = None
        self._prompt_memories = deque()
        self._frame_memories = deque(maxlen=self.memory_size)
        self._seed_seq = None
        self._generation = 0
        self._load_count = 0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def initialized(self) -> bool:
        return bool(self._prompt_memories)

    @property
    def seed_seq(self) -> Optional[int]:
        return self._seed_seq

    @property
    def memory_count(self) -> int:
        return len(self._frame_memories)

    @property
    def load_count(self) -> int:
        return self._load_count

    def _synchronize(self) -> None:
        if (
            self._torch is not None
            and self.device.startswith("cuda")
            and self._torch.cuda.is_available()
        ):
            self._torch.cuda.synchronize(self.device)

    def _image_config(self) -> dict:
        return {
            "max_side_length": self.max_side_length,
            "use_square_sizing": self.use_square_sizing,
        }

    def load(self) -> float:
        """Load the checkpoint once; repeated calls are no-ops."""
        if self.loaded:
            return 0.0
        if not self.checkpoint.is_file():
            raise RuntimeError(f"SAM2.1 checkpoint not found: {self.checkpoint}")
        if self.device.startswith("cuda"):
            try:
                import torch
            except ImportError as error:
                raise RuntimeError("torch is required for CUDA tracking") from error
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is not available")
        started = time.perf_counter()
        self._model, self._torch = self._model_loader(
            self.checkpoint, self.muggled_root, self.device, self.dtype
        )
        self._load_count += 1
        self._synchronize()
        return (time.perf_counter() - started) * 1000.0

    def reset(self) -> None:
        """Clear prompt/frame memory without unloading the resident model."""
        self._prompt_memories.clear()
        self._frame_memories.clear()
        self._seed_seq = None
        self._generation += 1

    def propose_seed(
        self,
        bgr: np.ndarray,
        *,
        source_seq: int,
        positive_points: Iterable[Sequence[float]],
        negative_points: Optional[Iterable[Sequence[float]]] = None,
    ) -> SeedCandidate:
        """Build a point-prompt mask without changing active tracking memory."""
        if not self.loaded:
            raise RuntimeError("tracker model is not loaded")
        bgr = normalize_bgr(bgr)
        positive = normalize_points(positive_points, "positive")
        negative = normalize_points(negative_points, "negative")
        if not positive:
            raise ValueError("at least one positive point is required")

        self._synchronize()
        started = time.perf_counter()
        encoded = self._model.encode_image(bgr, **self._image_config())
        logits, _unused_memory = self._model.encode_prompt_memory(
            encoded, [], positive, negative, mask_index=None
        )
        mask = logits_to_mask(
            logits, bgr.shape, self._torch, threshold=self.mask_threshold
        )
        self._synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not np.any(mask):
            raise RuntimeError("point prompts produced an empty seed mask")
        return SeedCandidate(
            source_seq=int(source_seq),
            mask=mask,
            positive_points=positive,
            negative_points=negative,
            inference_ms=elapsed_ms,
        )

    def accept_seed(
        self, bgr: np.ndarray, approved_mask: np.ndarray, *, source_seq: int
    ) -> float:
        """Replace all tracking memory with an operator-approved dense mask."""
        if not self.loaded:
            raise RuntimeError("tracker model is not loaded")
        bgr = normalize_bgr(bgr)
        approved_mask = normalize_mask(approved_mask, bgr.shape)
        self._synchronize()
        started = time.perf_counter()
        encoded = self._model.encode_image(bgr, **self._image_config())
        prompt_memory = self._model.encode_prompt_memory_from_mask(
            encoded, approved_mask
        )
        self._synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._generation += 1
        self._prompt_memories = deque([prompt_memory])
        self._frame_memories.clear()
        self._seed_seq = int(source_seq)
        return elapsed_ms

    def predict(self, bgr: np.ndarray, *, source_seq: int) -> TrackingPrediction:
        """Predict one frame without mutating the memory bank."""
        if not self.initialized:
            raise RuntimeError("an approved seed is required before tracking")
        bgr = normalize_bgr(bgr)
        self._synchronize()
        inference_started = time.perf_counter()
        encode_started = inference_started
        encoded = self._model.encode_image(bgr, **self._image_config())
        self._synchronize()
        encode_ms = (time.perf_counter() - encode_started) * 1000.0
        track_started = time.perf_counter()
        mask_logits, predicted_ious, pointers, object_scores = (
            self._model.step_video_masking(
                encoded,
                self._prompt_memories,
                self._frame_memories,
                return_best_only=True,
            )
        )
        self._synchronize()
        track_ms = (time.perf_counter() - track_started) * 1000.0
        mask = logits_to_mask(
            mask_logits, bgr.shape, self._torch, threshold=self.mask_threshold
        )
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        return TrackingPrediction(
            source_seq=int(source_seq),
            mask=mask,
            object_score=tensor_scalar(object_scores),
            predicted_iou=tensor_scalar(predicted_ious),
            encode_ms=encode_ms,
            track_ms=track_ms,
            inference_ms=inference_ms,
            generation=self._generation,
            _encoded=encoded,
            _mask_logits=mask_logits,
            _pointers=pointers,
            _object_scores=object_scores,
        )

    def commit(self, prediction: TrackingPrediction) -> float:
        """Encode a trusted prediction into the bounded recent-memory bank."""
        if prediction.committed:
            raise RuntimeError("prediction was already committed")
        if prediction.generation != self._generation:
            raise RuntimeError("prediction belongs to an obsolete tracker generation")
        if not np.any(prediction.mask):
            raise ValueError("an empty prediction cannot be committed")
        self._synchronize()
        started = time.perf_counter()
        encoded_memory = self._model.encode_frame_memory(
            prediction._encoded,
            prediction._mask_logits,
            prediction._pointers,
            prediction._object_scores,
        )
        self._frame_memories.append(encoded_memory)
        self._synchronize()
        prediction.memory_ms = (time.perf_counter() - started) * 1000.0
        prediction.committed = True
        return prediction.memory_ms
