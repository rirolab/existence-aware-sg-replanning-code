"""Camera pose contract with an explicit transform convention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraPose:
    """Rigid transform mapping camera optical coordinates into world coordinates."""

    T_world_camera: np.ndarray

    def __post_init__(self) -> None:
        transform = np.array(self.T_world_camera, dtype=np.float64, copy=True)
        if transform.shape != (4, 4):
            raise ValueError("T_world_camera must have shape (4, 4)")
        if not np.isfinite(transform).all():
            raise ValueError("T_world_camera must be finite")
        if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7):
            raise ValueError("T_world_camera must be a homogeneous transform")
        rotation = transform[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
            raise ValueError("camera pose rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
            raise ValueError("camera pose rotation must have determinant +1")
        transform.setflags(write=False)
        object.__setattr__(self, "T_world_camera", transform)

    @property
    def rotation(self) -> np.ndarray:
        return self.T_world_camera[:3, :3]

    @property
    def translation(self) -> np.ndarray:
        return self.T_world_camera[:3, 3]

    @classmethod
    def identity(cls) -> "CameraPose":
        return cls(np.eye(4, dtype=np.float64))
