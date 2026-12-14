"""Index-aligned point-cloud contracts for the 3D lifting boundary."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detection import Detection2D


def _validated_observations(
    *,
    points: np.ndarray,
    pixels_uv: np.ndarray,
    colors_rgb: np.ndarray,
    require_positive_z: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz = np.array(points, dtype=np.float32, copy=True)
    pixels = np.array(pixels_uv, dtype=np.int32, copy=True)
    colors = np.array(colors_rgb, dtype=np.uint8, copy=True)
    if xyz.ndim != 2 or xyz.shape[1:] != (3,):
        raise ValueError("point coordinates must have shape (N, 3)")
    count = xyz.shape[0]
    if count < 1:
        raise ValueError("point cloud must contain at least one point")
    if pixels.shape != (count, 2):
        raise ValueError("pixels_uv must have shape (N, 2)")
    if colors.shape != (count, 3):
        raise ValueError("colors_rgb must have shape (N, 3)")
    if not np.isfinite(xyz).all():
        raise ValueError("point coordinates must be finite")
    if require_positive_z and (xyz[:, 2] <= 0.0).any():
        raise ValueError("point depth must be positive")
    for array in (xyz, pixels, colors):
        array.setflags(write=False)
    return xyz, pixels, colors


@dataclass(frozen=True)
class CameraPointCloud:
    """Masked RGB-D observations expressed in camera optical coordinates."""

    points_camera: np.ndarray
    pixels_uv: np.ndarray
    colors_rgb: np.ndarray
    detection: Detection2D
    frame_id: str

    def __post_init__(self) -> None:
        points, pixels, colors = _validated_observations(
            points=self.points_camera,
            pixels_uv=self.pixels_uv,
            colors_rgb=self.colors_rgb,
            require_positive_z=True,
        )
        if not str(self.frame_id).strip():
            raise ValueError("frame_id must be non-empty")
        object.__setattr__(self, "points_camera", points)
        object.__setattr__(self, "pixels_uv", pixels)
        object.__setattr__(self, "colors_rgb", colors)

    @property
    def point_count(self) -> int:
        return int(self.points_camera.shape[0])


@dataclass(frozen=True)
class ObjectPointCloud:
    """One detected instance surface expressed in the persistent world frame."""

    points_world: np.ndarray
    pixels_uv: np.ndarray
    colors_rgb: np.ndarray
    detection: Detection2D
    frame_id: str

    def __post_init__(self) -> None:
        points, pixels, colors = _validated_observations(
            points=self.points_world,
            pixels_uv=self.pixels_uv,
            colors_rgb=self.colors_rgb,
            require_positive_z=False,
        )
        if not str(self.frame_id).strip():
            raise ValueError("frame_id must be non-empty")
        object.__setattr__(self, "points_world", points)
        object.__setattr__(self, "pixels_uv", pixels)
        object.__setattr__(self, "colors_rgb", colors)

    @property
    def point_count(self) -> int:
        return int(self.points_world.shape[0])
