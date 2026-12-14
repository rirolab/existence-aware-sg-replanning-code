"""ROS-independent world points and colors for active-map visualization."""

from __future__ import annotations

import numpy as np

from .active_geometry import ActiveGeometrySnapshot
from .coordinates import voxel_indices_to_world_centers
from .types import VoxelGridSpec


def active_snapshot_points_and_colors(
    snapshot: ActiveGeometrySnapshot,
    grid: VoxelGridSpec,
    *,
    minimum_probability: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Color occupied belief from red through yellow to green."""

    minimum_probability = float(minimum_probability)
    if not np.isfinite(minimum_probability) or not 0.0 <= minimum_probability <= 1.0:
        raise ValueError("minimum_probability must be finite and in [0, 1]")
    clipped = np.clip(snapshot.occupancy_log_odds.astype(np.float64), -30.0, 30.0)
    probabilities = 1.0 / (1.0 + np.exp(-clipped))
    visible = probabilities >= minimum_probability
    points = voxel_indices_to_world_centers(
        snapshot.voxel_indices[visible], grid
    ).astype(np.float32)
    probabilities = probabilities[visible]
    colors = np.column_stack(
        (
            np.rint(255.0 * (1.0 - probabilities)),
            np.rint(255.0 * probabilities),
            np.full(probabilities.shape, 32.0),
        )
    ).astype(np.uint8)
    return points, colors
