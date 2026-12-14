"""Portable, pickle-free storage for a persistent global voxel map."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .belief import SemanticBelief, VoxelBeliefState
from .global_map import PersistentGlobalVoxelMap
from .types import VoxelGridSpec


def save_global_voxel_map_npz(
    path: str | Path,
    global_map: PersistentGlobalVoxelMap,
) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(global_map.items())
    indices = np.asarray([key for key, _ in items], dtype=np.int64).reshape(-1, 3)
    occupancy = np.asarray(
        [state.occupancy_log_odds for _, state in items], dtype=np.float64
    )
    observation_counts = np.asarray(
        [state.observation_count for _, state in items], dtype=np.int64
    )
    last_observed_frames = np.asarray(
        [state.last_observed_frame or "" for _, state in items]
    )
    label_counts = np.asarray(
        [len(state.semantics.labels) for _, state in items], dtype=np.int64
    )
    semantic_offsets = np.concatenate(
        ([0], np.cumsum(label_counts, dtype=np.int64))
    )
    if items:
        semantic_labels = np.concatenate(
            [np.asarray(state.semantics.labels) for _, state in items]
        )
        semantic_log_probabilities = np.concatenate(
            [state.semantics.log_probabilities for _, state in items]
        )
    else:
        semantic_labels = np.empty((0,), dtype="<U1")
        semantic_log_probabilities = np.empty((0,), dtype=np.float64)

    np.savez_compressed(
        output,
        schema_version=np.int64(1),
        coordinate_frame=np.asarray("world_voxel_index"),
        voxel_size_m=np.float64(global_map.grid.voxel_size_m),
        origin_world=np.asarray(global_map.grid.origin_world, dtype=np.float64),
        voxel_indices=indices,
        occupancy_log_odds=occupancy,
        observation_counts=observation_counts,
        last_observed_frames=last_observed_frames,
        semantic_offsets=semantic_offsets,
        semantic_labels=semantic_labels,
        semantic_log_probabilities=semantic_log_probabilities,
    )
    return output


def load_global_voxel_map_npz(path: str | Path) -> PersistentGlobalVoxelMap:
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        if int(np.asarray(data["schema_version"]).item()) != 1:
            raise ValueError("unsupported global-voxel-map schema version")
        if str(np.asarray(data["coordinate_frame"]).item()) != "world_voxel_index":
            raise ValueError("global voxels must use world_voxel_index coordinates")
        grid = VoxelGridSpec(
            voxel_size_m=float(np.asarray(data["voxel_size_m"]).item()),
            origin_world=tuple(float(value) for value in data["origin_world"]),
        )
        indices = np.asarray(data["voxel_indices"], dtype=np.int64)
        occupancy = np.asarray(data["occupancy_log_odds"], dtype=np.float64)
        observation_counts = np.asarray(data["observation_counts"], dtype=np.int64)
        last_observed_frames = np.asarray(data["last_observed_frames"])
        semantic_offsets = np.asarray(data["semantic_offsets"], dtype=np.int64)
        semantic_labels = np.asarray(data["semantic_labels"])
        semantic_logs = np.asarray(data["semantic_log_probabilities"], dtype=np.float64)

    voxel_count = indices.shape[0]
    if indices.shape != (voxel_count, 3):
        raise ValueError("global voxel indices must have shape (N, 3)")
    if (
        occupancy.shape != (voxel_count,)
        or observation_counts.shape != (voxel_count,)
        or last_observed_frames.shape != (voxel_count,)
    ):
        raise ValueError("global voxel state arrays are not index-aligned")
    if semantic_offsets.shape != (voxel_count + 1,) or semantic_offsets[0] != 0:
        raise ValueError("global voxel semantic offsets are invalid")
    if (
        np.any(np.diff(semantic_offsets) < 1)
        or semantic_offsets[-1] != semantic_labels.shape[0]
        or semantic_logs.shape != semantic_labels.shape
    ):
        raise ValueError("global voxel semantic ranges are invalid")

    states = []
    for voxel_index in range(voxel_count):
        start = semantic_offsets[voxel_index]
        stop = semantic_offsets[voxel_index + 1]
        semantics = SemanticBelief(
            labels=tuple(str(label) for label in semantic_labels[start:stop]),
            log_probabilities=semantic_logs[start:stop],
        )
        states.append(
            (
                indices[voxel_index],
                VoxelBeliefState(
                    occupancy_log_odds=occupancy[voxel_index],
                    semantics=semantics,
                    observation_count=observation_counts[voxel_index],
                    last_observed_frame=str(last_observed_frames[voxel_index]) or None,
                ),
            )
        )
    return PersistentGlobalVoxelMap.from_states(grid, states)
