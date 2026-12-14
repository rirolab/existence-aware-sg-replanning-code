"""Object-local height envelopes for container geometry observations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def object_local_z(points_world: np.ndarray, T_world_object: np.ndarray) -> np.ndarray:
    """Express world points in object coordinates and return their local height."""

    points = np.asarray(points_world, dtype=np.float64)
    transform = np.asarray(T_world_object, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world must have shape (N, 3)")
    if transform.shape != (4, 4):
        raise ValueError("T_world_object must have shape (4, 4)")
    return ((points - transform[:3, 3]) @ transform[:3, :3])[:, 2]


@dataclass
class ContainerHeightCalibrator:
    """Calibrate and apply a robust object-local container height envelope."""

    required_observations: int = 3
    quantile_low: float = 0.02
    quantile_high: float = 0.98
    margin_m: float = 0.02
    minimum_points: int = 50
    _samples: list[np.ndarray] = field(default_factory=list, init=False, repr=False)
    _accepted_observation_count: int = field(default=0, init=False, repr=False)
    lower_m: float | None = field(default=None, init=False)
    upper_m: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.required_observations < 1:
            raise ValueError("required_observations must be positive")
        if not 0.0 <= self.quantile_low < self.quantile_high <= 1.0:
            raise ValueError("height quantiles must satisfy 0 <= low < high <= 1")
        if self.margin_m < 0.0:
            raise ValueError("margin_m must be non-negative")
        if self.minimum_points < 1:
            raise ValueError("minimum_points must be positive")

    @property
    def observation_count(self) -> int:
        return self._accepted_observation_count

    @property
    def ready(self) -> bool:
        return self.lower_m is not None and self.upper_m is not None

    def observe(self, points_world: np.ndarray, T_world_object: np.ndarray) -> bool:
        """Add one clean container observation; return whether it became ready."""

        if self.ready:
            return False
        local_z = object_local_z(points_world, T_world_object)
        local_z = local_z[np.isfinite(local_z)]
        if len(local_z) < self.minimum_points:
            return False
        self._samples.append(local_z)
        self._accepted_observation_count += 1
        if len(self._samples) < self.required_observations:
            return False
        samples = np.concatenate(self._samples)
        self.lower_m = float(np.quantile(samples, self.quantile_low) - self.margin_m)
        self.upper_m = float(np.quantile(samples, self.quantile_high) + self.margin_m)
        self._samples.clear()
        return True

    def keep_mask(self, points_world: np.ndarray, T_world_object: np.ndarray) -> np.ndarray:
        """Keep points inside the calibrated local height range."""

        count = len(points_world)
        if not self.ready:
            return np.ones(count, dtype=bool)
        assert self.lower_m is not None and self.upper_m is not None
        local_z = object_local_z(points_world, T_world_object)
        return np.isfinite(local_z) & (local_z >= self.lower_m) & (local_z <= self.upper_m)
