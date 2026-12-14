"""Atomic, pickle-free checkpoints for the online active geometry map."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .active_geometry import ActiveGeometrySnapshot, BlockHashedActiveGeometryMap
from .types import VoxelGridSpec


ACTIVE_GEOMETRY_SCHEMA_VERSION = 1


def save_active_geometry_npz(
    path: str | Path,
    active_map: BlockHashedActiveGeometryMap,
    *,
    sequence_id: int,
) -> Path:
    """Atomically replace one complete online-map checkpoint."""

    return save_active_geometry_snapshot_npz(
        path,
        active_map.snapshot(),
        grid=active_map.grid,
        block_size=active_map.block_size,
        sequence_id=sequence_id,
    )


def save_active_geometry_snapshot_npz(
    path: str | Path,
    snapshot: ActiveGeometrySnapshot,
    *,
    grid: VoxelGridSpec,
    block_size: int,
    sequence_id: int,
) -> Path:
    """Write an immutable snapshot without holding the live map lock."""

    output = Path(path).expanduser().resolve()
    sequence_id = int(sequence_id)
    if sequence_id < 0:
        raise ValueError("sequence_id must be non-negative")
    block_size = int(block_size)
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez(
            stream,
            schema_version=np.int64(ACTIVE_GEOMETRY_SCHEMA_VERSION),
            coordinate_frame=np.asarray("world_voxel_index"),
            voxel_size_m=np.float64(grid.voxel_size_m),
            origin_world=np.asarray(grid.origin_world, dtype=np.float64),
            block_size=np.int64(block_size),
            sequence_id=np.int64(sequence_id),
            voxel_indices=snapshot.voxel_indices,
            occupancy_log_odds=snapshot.occupancy_log_odds,
            observation_counts=snapshot.observation_counts,
            last_observed_sequences=snapshot.last_observed_sequences,
            disappearance_streaks=snapshot.disappearance_streaks,
        )
    os.replace(temporary, output)
    return output


def load_active_geometry_npz(
    path: str | Path,
) -> tuple[BlockHashedActiveGeometryMap, int]:
    """Restore hashed geometry and the next online sequence identifier."""

    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        if int(data["schema_version"].item()) != ACTIVE_GEOMETRY_SCHEMA_VERSION:
            raise ValueError("unsupported active-geometry schema version")
        if str(data["coordinate_frame"].item()) != "world_voxel_index":
            raise ValueError("active geometry must use world voxel indices")
        grid = VoxelGridSpec(
            voxel_size_m=float(data["voxel_size_m"].item()),
            origin_world=tuple(float(value) for value in data["origin_world"]),
        )
        block_size = int(data["block_size"].item())
        sequence_id = int(data["sequence_id"].item())
        snapshot = ActiveGeometrySnapshot(
            voxel_indices=data["voxel_indices"],
            occupancy_log_odds=data["occupancy_log_odds"],
            observation_counts=data["observation_counts"],
            last_observed_sequences=data["last_observed_sequences"],
            disappearance_streaks=data["disappearance_streaks"],
        )
    if sequence_id < 0:
        raise ValueError("checkpoint sequence_id must be non-negative")
    return (
        BlockHashedActiveGeometryMap.from_snapshot(
            grid, snapshot, block_size=block_size
        ),
        sequence_id,
    )
