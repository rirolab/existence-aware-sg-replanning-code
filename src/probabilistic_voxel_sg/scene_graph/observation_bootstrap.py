"""Observation geometry until the object's accumulated surface becomes usable."""

from dataclasses import dataclass, field

import numpy as np

from .final_geometry import FinalWorldGeometry, finalize_world_geometry


@dataclass
class ObservationAABBBootstrap:
    """Keep accepted observations in object coordinates; hand off only once.

    This cache supplies boxes, not active voxel evidence. After handoff it is
    discarded and cannot resurrect old geometry if active voxels disappear.
    """

    handed_off: bool = False
    observation_frame: int | None = None
    _points_local: np.ndarray | None = field(default=None, repr=False)

    def observe(self, points_world: np.ndarray, pose: np.ndarray, frame: int) -> None:
        if self.handed_off:
            return
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("bootstrap points must be finite Nx3 points")
        if not len(points):
            return
        self._points_local = (points - pose[:3, 3]) @ pose[:3, :3]
        self.observation_frame = frame

    def resolve(
        self, active: FinalWorldGeometry, object_id: str, label: str,
        pose: np.ndarray, voxel_size_m: float, **geometry_options,
    ) -> tuple[FinalWorldGeometry, str]:
        if active.aabb is not None:
            self.handed_off = True
            self._points_local = None
            return active, "accumulated_voxels"
        if self.handed_off or self._points_local is None:
            return active, "unavailable"
        points_world = self._points_local @ pose[:3, :3].T + pose[:3, 3]
        observation = finalize_world_geometry(
            object_id, label, points_world, voxel_size_m, **geometry_options
        )
        return observation, (
            "observation_bootstrap" if observation.aabb is not None else "unavailable"
        )
