"""Same-frame YOLO person segmentation for dynamic foreground protection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class ForegroundOcclusionConfig:
    person_segmentation_enabled: bool = True
    person_confidence: float = 0.25
    person_image_size: int = 640
    person_half: bool = True
    person_dilation_px: int = 8
    reliability_exponent: float = 2.0


@dataclass(frozen=True)
class PersonMaskResult:
    mask: np.ndarray
    person_count: int
    inference_ms: float | None
    state: str
    error: str | None = None


def load_foreground_occlusion_config(path: Path | str) -> ForegroundOcclusionConfig:
    source = Path(path).expanduser().resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    values = payload.get("foreground_occlusion", {})
    person = values.get("person_segmentation", {})
    config = ForegroundOcclusionConfig(
        person_segmentation_enabled=bool(person.get("enabled", True)),
        person_confidence=float(person.get("confidence", 0.25)),
        person_image_size=int(person.get("image_size", 640)),
        person_half=bool(person.get("half", True)),
        person_dilation_px=int(person.get("dilation_px", 8)),
        reliability_exponent=float(values.get("reliability_exponent", 2.0)),
    )
    if not 0.0 <= config.person_confidence <= 1.0:
        raise ValueError("person segmentation confidence must be in [0, 1]")
    if config.person_image_size <= 0 or config.person_dilation_px < 0:
        raise ValueError("person segmentation image_size and dilation_px are invalid")
    if config.reliability_exponent <= 0.0:
        raise ValueError("foreground occlusion reliability_exponent must be positive")
    return config


def union_person_masks(result: object, output_shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Return the union of YOLO COCO-person masks at the RGB frame size."""

    height, width = (int(output_shape[0]), int(output_shape[1]))
    union = np.zeros((height, width), dtype=bool)
    masks = getattr(result, "masks", None)
    data = None if masks is None else getattr(masks, "data", None)
    if data is None:
        return union, 0
    arrays = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
    if arrays.ndim == 2:
        arrays = arrays[None, ...]
    if arrays.ndim != 3:
        raise ValueError("YOLO segmentation masks must have shape NxHxW")
    for mask in arrays:
        if mask.shape != (height, width):
            mask = cv2.resize(
                np.asarray(mask, dtype=np.float32), (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        union |= np.asarray(mask) > 0.5
    return union, int(arrays.shape[0])


def dilate_person_mask(mask: np.ndarray, dilation_px: int) -> np.ndarray:
    """Apply the explicit protection margin used for person/object overlap."""

    raw = np.asarray(mask, dtype=bool)
    radius = int(dilation_px)
    if raw.ndim != 2:
        raise ValueError("person mask must be 2D")
    if radius < 0:
        raise ValueError("person mask dilation must be non-negative")
    if radius == 0 or not np.any(raw):
        return raw.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(raw.astype(np.uint8), kernel).astype(bool)


def foreground_occlusion_probability(
    *,
    depth_occlusion: float,
    robot_overlap: float,
    human_overlap: float,
) -> float:
    """Fuse independent foreground explanations without a discrete hold state."""

    depth = float(np.clip(depth_occlusion, 0.0, 1.0))
    robot = float(np.clip(robot_overlap, 0.0, 1.0))
    human = float(np.clip(human_overlap, 0.0, 1.0))
    return float(1.0 - (1.0 - depth) * (1.0 - robot) * (1.0 - human))


def reliable_observation_probability(
    foreground_occlusion: float, *, exponent: float
) -> float:
    """Convert foreground occlusion into a continuous pose/geometry weight."""

    power = float(exponent)
    if power <= 0.0:
        raise ValueError("foreground occlusion exponent must be positive")
    return float((1.0 - np.clip(foreground_occlusion, 0.0, 1.0)) ** power)


class PersonMaskSegmenter:
    """Resident YOLO person segmenter; failures degrade to an explicit empty mask."""

    def __init__(
        self,
        *,
        weights: Path,
        confidence: float,
        image_size: int,
        device: str,
        half: bool,
    ) -> None:
        self.weights = Path(weights).expanduser().resolve()
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.device = str(device)
        self.half = bool(half)
        if not self.weights.is_file():
            raise FileNotFoundError(f"YOLO person segmentation weight not found: {self.weights}")
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError("ultralytics is required for YOLO person segmentation") from error
        self._model = YOLO(str(self.weights))

    def infer(self, image_rgb: np.ndarray) -> PersonMaskResult:
        image = np.asarray(image_rgb, dtype=np.uint8)
        empty = np.zeros(image.shape[:2], dtype=bool)
        started = perf_counter()
        try:
            results = self._model.predict(
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                classes=[0], conf=self.confidence, imgsz=self.image_size,
                device=self.device, half=self.half, verbose=False, retina_masks=True,
            )
            mask, person_count = union_person_masks(results[0], image.shape[:2])
        except Exception as error:  # A protection signal must not stop live mapping.
            return PersonMaskResult(
                mask=empty, person_count=0,
                inference_ms=(perf_counter() - started) * 1e3,
                state="UNAVAILABLE", error=f"{type(error).__name__}: {error}",
            )
        return PersonMaskResult(
            mask=mask, person_count=person_count,
            inference_ms=(perf_counter() - started) * 1e3,
            state="DETECTED" if person_count else "CLEAR",
        )
