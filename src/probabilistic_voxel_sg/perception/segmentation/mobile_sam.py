"""Standalone Ultralytics MobileSAM box-prompt adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D, InstanceMask


@dataclass(frozen=True)
class MobileSamConfig:
    weights: Path
    device: str | None = None
    mask_threshold: float = 0.5
    min_mask_pixels: int = 1

    def validate(self, *, require_weights: bool = True) -> None:
        if require_weights and not Path(self.weights).expanduser().is_file():
            raise FileNotFoundError(f"MobileSAM weights not found: {self.weights}")
        if not 0.0 <= float(self.mask_threshold) <= 1.0:
            raise ValueError("mask_threshold must be in [0, 1]")
        if int(self.min_mask_pixels) < 1:
            raise ValueError("min_mask_pixels must be positive")


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("OpenCV is required to resize MobileSAM masks") from exc
    return cv2.resize(
        mask.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


class MobileSamSegmenter:
    """One resident MobileSAM model; detections remain owned by the caller."""

    def __init__(self, config: MobileSamConfig, *, model: Any | None = None):
        config.validate(require_weights=model is None)
        self.config = config
        if model is not None:
            self.model = model
            return
        try:
            from ultralytics import SAM
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for MobileSAM; install the perception extra"
            ) from exc
        self.model = SAM(str(Path(config.weights).expanduser().resolve()))

    def segment(
        self, image_rgb: np.ndarray, detections: Sequence[Detection2D]
    ) -> list[InstanceMask]:
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("MobileSAM input must be a uint8 RGB image")
        started = perf_counter()
        self.last_timings_ms = {}
        prompts = list(detections)
        if not prompts:
            return []
        height, width = image.shape[:2]
        for detection in prompts:
            x1, y1, x2, y2 = detection.bbox_xyxy
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                raise ValueError(
                    f"MobileSAM bbox is outside the {width}x{height} image: "
                    f"{detection.bbox_xyxy}"
                )
        bboxes = np.asarray(
            [detection.bbox_xyxy for detection in prompts], dtype=np.float32
        )
        image_bgr = np.ascontiguousarray(image[..., ::-1])
        kwargs: dict[str, Any] = {
            "bboxes": bboxes,
            "verbose": False,
        }
        if self.config.device is not None:
            kwargs["device"] = self.config.device
        self.last_timings_ms['sam_prompt_prepare_ms'] = (perf_counter() - started) * 1000
        started = perf_counter()
        results = self.model(image_bgr, **kwargs)
        self.last_timings_ms['sam_api_ms'] = (perf_counter() - started) * 1000
        if results:
            for key, value in (getattr(results[0], 'speed', {}) or {}).items():
                if value is not None:
                    self.last_timings_ms['sam_internal_' + key + '_ms'] = float(value)
        started = perf_counter()
        if not results:
            raise RuntimeError("MobileSAM returned no result")
        masks_object = getattr(results[0], "masks", None)
        if masks_object is None or getattr(masks_object, "data", None) is None:
            raise RuntimeError("MobileSAM returned no masks")
        mask_scores = _to_numpy(masks_object.data)
        if mask_scores.ndim == 2:
            mask_scores = mask_scores[None]
        if mask_scores.ndim != 3 or mask_scores.shape[0] != len(prompts):
            raise RuntimeError(
                "MobileSAM mask count does not match detection count: "
                f"{mask_scores.shape[0] if mask_scores.ndim else 0} != {len(prompts)}"
            )
        instances: list[InstanceMask] = []
        for detection, score_mask in zip(prompts, mask_scores):
            score_mask = _resize_mask(score_mask, width, height)
            mask = score_mask >= self.config.mask_threshold
            pixels = int(np.count_nonzero(mask))
            if pixels < self.config.min_mask_pixels:
                raise RuntimeError(
                    f"MobileSAM mask for {detection.label!r} is too small: "
                    f"{pixels} < {self.config.min_mask_pixels}"
                )
            instances.append(InstanceMask(detection=detection, mask=mask))
        self.last_timings_ms['sam_mask_download_resize_ms'] = (perf_counter() - started) * 1000
        return instances
