"""Small NumPy post-processing functions independent of model frameworks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D


def normalize_label(value: str) -> str:
    return " ".join(str(value).lower().replace(".", " ").split())


def phrase_to_label(phrase: str, vocabulary: Sequence[str]) -> str | None:
    normalized_phrase = normalize_label(phrase)
    normalized = [(normalize_label(label), str(label)) for label in vocabulary]
    for candidate, original in normalized:
        if normalized_phrase == candidate:
            return original
    partial = [
        (len(candidate), original)
        for candidate, original in normalized
        if candidate in normalized_phrase or normalized_phrase in candidate
    ]
    return max(partial)[1] if partial else None


def clamp_normalized_cxcywh(
    box: Sequence[float], *, width: int, height: int
) -> tuple[float, float, float, float] | None:
    cx, cy, box_width, box_height = [float(value) for value in box]
    x1 = np.clip((cx - box_width / 2.0) * width, 0.0, float(width - 1))
    y1 = np.clip((cy - box_height / 2.0) * height, 0.0, float(height - 1))
    x2 = np.clip((cx + box_width / 2.0) * width, 0.0, float(width - 1))
    y2 = np.clip((cy + box_height / 2.0) * height, 0.0, float(height - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return float(x1), float(y1), float(x2), float(y2)


def _iou(a: Detection2D, b: Detection2D) -> float:
    ax1, ay1, ax2, ay2 = a.bbox_xyxy
    bx1, by1, bx2, by2 = b.bbox_xyxy
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def class_aware_nms(
    detections: Sequence[Detection2D], iou_threshold: float
) -> list[Detection2D]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("NMS IoU threshold must be in [0, 1]")
    output: list[Detection2D] = []
    for candidate in sorted(detections, key=lambda item: item.score, reverse=True):
        if any(
            kept.label == candidate.label and _iou(kept, candidate) > iou_threshold
            for kept in output
        ):
            continue
        output.append(candidate)
    return output
