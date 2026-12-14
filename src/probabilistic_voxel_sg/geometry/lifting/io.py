"""Portable variable-length object point-cloud storage without pickle."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D, ObjectPointCloud


def save_object_clouds_npz(
    path: str | Path,
    clouds: Sequence[ObjectPointCloud],
) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    items = list(clouds)
    counts = np.asarray([cloud.point_count for cloud in items], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    if items:
        points = np.concatenate([cloud.points_world for cloud in items], axis=0)
        pixels = np.concatenate([cloud.pixels_uv for cloud in items], axis=0)
        colors = np.concatenate([cloud.colors_rgb for cloud in items], axis=0)
        boxes = np.asarray(
            [cloud.detection.bbox_xyxy for cloud in items], dtype=np.float32
        )
        labels = np.asarray([cloud.detection.label for cloud in items])
        scores = np.asarray([cloud.detection.score for cloud in items], dtype=np.float32)
        frame_ids = np.asarray([cloud.frame_id for cloud in items])
    else:
        points = np.empty((0, 3), dtype=np.float32)
        pixels = np.empty((0, 2), dtype=np.int32)
        colors = np.empty((0, 3), dtype=np.uint8)
        boxes = np.empty((0, 4), dtype=np.float32)
        labels = np.empty((0,), dtype="<U1")
        scores = np.empty((0,), dtype=np.float32)
        frame_ids = np.empty((0,), dtype="<U1")
    np.savez_compressed(
        output,
        schema_version=np.int64(1),
        coordinate_frame=np.asarray("world"),
        points_world=points,
        pixels_uv=pixels,
        colors_rgb=colors,
        offsets=offsets,
        bboxes_xyxy=boxes,
        labels=labels,
        scores=scores,
        frame_ids=frame_ids,
    )
    return output


def load_object_clouds_npz(path: str | Path) -> list[ObjectPointCloud]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        if int(np.asarray(data["schema_version"]).item()) != 1:
            raise ValueError("unsupported object-cloud schema version")
        if str(np.asarray(data["coordinate_frame"]).item()) != "world":
            raise ValueError("object point clouds must use the world coordinate frame")
        points = np.asarray(data["points_world"], dtype=np.float32)
        pixels = np.asarray(data["pixels_uv"], dtype=np.int32)
        colors = np.asarray(data["colors_rgb"], dtype=np.uint8)
        offsets = np.asarray(data["offsets"], dtype=np.int64)
        boxes = np.asarray(data["bboxes_xyxy"], dtype=np.float32)
        labels = np.asarray(data["labels"])
        scores = np.asarray(data["scores"], dtype=np.float32)
        frame_ids = np.asarray(data["frame_ids"])
    count = labels.shape[0]
    if offsets.shape != (count + 1,) or offsets[0] != 0:
        raise ValueError("object-cloud offsets are invalid")
    if np.any(np.diff(offsets) <= 0) or offsets[-1] != points.shape[0]:
        raise ValueError("object-cloud offsets must define non-empty aligned ranges")
    if pixels.shape != (points.shape[0], 2) or colors.shape != (points.shape[0], 3):
        raise ValueError("object-cloud point observations are not index-aligned")
    if boxes.shape != (count, 4) or scores.shape != (count,) or frame_ids.shape != (count,):
        raise ValueError("object-cloud metadata is not index-aligned")
    return [
        ObjectPointCloud(
            points_world=points[offsets[index] : offsets[index + 1]],
            pixels_uv=pixels[offsets[index] : offsets[index + 1]],
            colors_rgb=colors[offsets[index] : offsets[index + 1]],
            detection=Detection2D(
                tuple(boxes[index]), str(labels[index]), float(scores[index])
            ),
            frame_id=str(frame_ids[index]),
        )
        for index in range(count)
    ]
