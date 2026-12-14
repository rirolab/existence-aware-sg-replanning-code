"""Constant-velocity Kalman pose smoothing with continuous outlier weights."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PoseUpdate:
    position_world_m: np.ndarray
    measurement_weight: float
    innovation_mahalanobis_squared: float


class RobustPoseFilter:
    """3D position filter with continuous depth-outlier and occlusion weights."""

    def __init__(self, position_world_m: np.ndarray, timestamp_s: float) -> None:
        position = np.asarray(position_world_m, dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("initial position must be a finite 3-vector")
        self._state = np.concatenate((position, np.zeros(3)))
        self._covariance = np.diag([0.01, 0.01, 0.01, 0.25, 0.25, 0.25])
        self._timestamp_s = float(timestamp_s)

    def update(
        self,
        measurement_world_m: np.ndarray | None,
        timestamp_s: float,
        depth_quality: float,
        *,
        measurement_weight: float = 1.0,
    ) -> PoseUpdate:
        measurement = (
            None if measurement_world_m is None
            else np.asarray(measurement_world_m, dtype=np.float64)
        )
        if measurement is not None and (
            measurement.shape != (3,) or not np.isfinite(measurement).all()
        ):
            raise ValueError("measurement must be a finite 3-vector when provided")
        dt = max(0.0, float(timestamp_s) - self._timestamp_s)
        observable = float(np.clip(measurement_weight, 0.0, 1.0))
        # Hold the posterior mean for an unreliable observation, but keep
        # growing its covariance with elapsed time. Previously both stopped,
        # leaving a stale pose overconfident after an occlusion.
        mean_transition = np.eye(6)
        mean_transition[:3, 3:] = np.eye(3) * (observable * dt)
        mean_transition[3:, 3:] = np.eye(3) * observable
        covariance_transition = np.eye(6)
        covariance_transition[:3, 3:] = np.eye(3) * dt
        acceleration_std = 1.0
        q = acceleration_std ** 2
        process = np.zeros((6, 6))
        process[:3, :3] = np.eye(3) * q * dt ** 4 / 4.0
        process[:3, 3:] = process[3:, :3] = np.eye(3) * q * dt ** 3 / 2.0
        process[3:, 3:] = np.eye(3) * q * dt ** 2
        predicted = mean_transition @ self._state
        covariance = (
            covariance_transition @ self._covariance @ covariance_transition.T
            + process
        )
        observation = np.zeros((3, 6)); observation[:, :3] = np.eye(3)
        depth_std = 0.02 / max(float(depth_quality), 1e-3)
        innovation_covariance = observation @ covariance @ observation.T + np.eye(3) * depth_std ** 2
        if measurement is None:
            self._state = predicted
            self._covariance = covariance
            self._timestamp_s = float(timestamp_s)
            return PoseUpdate(self._state[:3].copy(), 0.0, 0.0)
        residual = measurement - observation @ predicted
        mahalanobis = float(residual @ np.linalg.solve(innovation_covariance, residual))
        # Student-t influence fades a geometric outlier after the unified
        # observation weight has already expressed visibility and ownership.
        student_weight = float(min(1.0, 6.0 / (3.0 + mahalanobis)))
        weight = observable * student_weight
        gain = covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self._state = predicted + weight * (gain @ residual)
        self._covariance = covariance - weight * gain @ innovation_covariance @ gain.T
        self._timestamp_s = float(timestamp_s)
        return PoseUpdate(self._state[:3].copy(), weight, mahalanobis)
