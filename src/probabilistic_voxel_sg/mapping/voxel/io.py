"""Portable storage for a grid and variable-length object surface voxels."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D

from .types import VoxelGridSpec, VoxelizedObject


def save_voxelized_objects_npz(
    path: str | Path,
    grid: VoxelGridSpec,
    observations: Sequence[VoxelizedObject],
) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    items = list(observations)
    if any(item.grid != grid for item in items):
        raise ValueError("all saved observations must use the supplied voxel grid")
    counts_per_object = np.asarray(
        [item.voxel_count for item in items], dtype=np.int64
    )
    offsets = np.concatenate(([0], np.cumsum(counts_per_object, dtype=np.int64)))
    if items:
        indices = np.concatenate([item.voxel_indices for item in items], axis=0)
        point_counts = np.concatenate([item.point_counts for item in items], axis=0)
        colors = np.concatenate([item.mean_colors_rgb for item in items], axis=0)
        boxes = np.asarray([item.detection.bbox_xyxy for item in items], dtype=np.float32)
        labels = np.asarray([item.detection.label for item in items])
        scores = np.asarray([item.detection.score for item in items], dtype=np.float32)
        frame_ids = np.asarray([item.frame_id for item in items])
    else:
        indices = np.empty((0, 3), dtype=np.int64)
        point_counts = np.empty((0,), dtype=np.int64)
        colors = np.empty((0, 3), dtype=np.uint8)
        boxes = np.empty((0, 4), dtype=np.float32)
        labels = np.empty((0,), dtype="<U1")
        scores = np.empty((0,), dtype=np.float32)
        frame_ids = np.empty((0,), dtype="<U1")
    np.savez_compressed(
        output,
        schema_version=np.int64(1),
        coordinate_frame=np.asarray("world_voxel_index"),
        voxel_size_m=np.float64(grid.voxel_size_m),
        origin_world=np.asarray(grid.origin_world, dtype=np.float64),
        voxel_indices=indices,
        point_counts=point_counts,
        mean_colors_rgb=colors,
        offsets=offsets,
        bboxes_xyxy=boxes,
        labels=labels,
        scores=scores,
        frame_ids=frame_ids,
    )
    return output


def load_voxelized_objects_npz(
    path: str | Path,
) -> tuple[VoxelGridSpec, list[VoxelizedObject]]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        if int(np.asarray(data["schema_version"]).item()) != 1:
            raise ValueError("unsupported surface-voxel schema version")
        if str(np.asarray(data["coordinate_frame"]).item()) != "world_voxel_index":
            raise ValueError("surface voxels must use world_voxel_index coordinates")
        grid = VoxelGridSpec(
            voxel_size_m=float(np.asarray(data["voxel_size_m"]).item()),
            origin_world=tuple(float(value) for value in data["origin_world"]),
        )
        indices = np.asarray(data["voxel_indices"], dtype=np.int64)
        point_counts = np.asarray(data["point_counts"], dtype=np.int64)
        colors = np.asarray(data["mean_colors_rgb"], dtype=np.uint8)
        offsets = np.asarray(data["offsets"], dtype=np.int64)
        boxes = np.asarray(data["bboxes_xyxy"], dtype=np.float32)
        labels = np.asarray(data["labels"])
        scores = np.asarray(data["scores"], dtype=np.float32)
        frame_ids = np.asarray(data["frame_ids"])
    object_count = labels.shape[0]
    if offsets.shape != (object_count + 1,) or offsets[0] != 0:
        raise ValueError("surface-voxel offsets are invalid")
    if np.any(np.diff(offsets) <= 0) or offsets[-1] != indices.shape[0]:
        raise ValueError("surface-voxel offsets must define non-empty object ranges")
    if point_counts.shape != (indices.shape[0],) or colors.shape != (indices.shape[0], 3):
        raise ValueError("surface-voxel values are not index-aligned")
    if boxes.shape != (object_count, 4) or scores.shape != (object_count,) or frame_ids.shape != (object_count,):
        raise ValueError("surface-voxel object metadata is not index-aligned")
    observations = [
        VoxelizedObject(
            grid=grid,
            voxel_indices=indices[offsets[index] : offsets[index + 1]],
            point_counts=point_counts[offsets[index] : offsets[index + 1]],
            mean_colors_rgb=colors[offsets[index] : offsets[index + 1]],
            detection=Detection2D(
                tuple(boxes[index]), str(labels[index]), float(scores[index])
            ),
            frame_id=str(frame_ids[index]),
        )
        for index in range(object_count)
    ]
    return grid, observations
