"""Runtime Gaussian--Uniform residual likelihood for unmatched old voxels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class GaussianUniformLikelihood:
    """Evaluate the fitted common-support log-likelihood-ratio ``g(Z)``.

    ``Z=[delta_d, delta_c]`` uses metres and raw RGB L2 respectively.  The
    Gaussian--Uniform mixture models ``O=1`` and the same Uniform component
    models ``O=0``. Inputs outside the predefined support or behind the
    occlusion gate return zero evidence rather than extrapolated evidence.
    """

    sigma_depth_m: float
    sigma_color_rgb: float
    epsilon: float
    depth_residual_support_m: tuple[float, float]
    color_support_rgb: tuple[float, float]
    occlusion_threshold_m: float

    @classmethod
    def from_json(cls, path: str | Path) -> "GaussianUniformLikelihood":
        source = Path(path)
        payload = json.loads(source.read_text())
        required = {
            "sigma_depth_m", "sigma_color_rgb", "epsilon",
            "depth_residual_support_m", "color_support_rgb",
            "occlusion_threshold_m",
        }
        missing = required.difference(payload)
        if missing:
            raise ValueError(
                f"Gaussian--Uniform config missing fields: {sorted(missing)}"
            )
        return cls(
            sigma_depth_m=float(payload["sigma_depth_m"]),
            sigma_color_rgb=float(payload["sigma_color_rgb"]),
            epsilon=float(payload["epsilon"]),
            depth_residual_support_m=tuple(map(float, payload["depth_residual_support_m"])),
            color_support_rgb=tuple(map(float, payload["color_support_rgb"])),
            occlusion_threshold_m=float(payload["occlusion_threshold_m"]),
        )

    def __post_init__(self) -> None:
        values = (self.sigma_depth_m, self.sigma_color_rgb, self.epsilon,
                  self.occlusion_threshold_m, *self.depth_residual_support_m,
                  *self.color_support_rgb)
        if not np.isfinite(values).all():
            raise ValueError("Gaussian--Uniform parameters must be finite")
        if self.sigma_depth_m <= 0 or self.sigma_color_rgb <= 0:
            raise ValueError("Gaussian standard deviations must be positive")
        if not 0 < self.epsilon < 1:
            raise ValueError("epsilon must lie in (0, 1)")
        d0, d1 = self.depth_residual_support_m
        c0, c1 = self.color_support_rgb
        if not d0 < d1 or not c0 < c1:
            raise ValueError("likelihood support bounds must be ordered")
        if not d0 <= self.occlusion_threshold_m <= d1:
            raise ValueError("occlusion gate must lie in depth residual support")

    @property
    def uniform_density(self) -> float:
        d0, d1 = self.depth_residual_support_m
        c0, c1 = self.color_support_rgb
        return 1.0 / ((d1 - d0) * (c1 - c0))

    @property
    def lower_bound(self) -> float:
        return float(np.log(self.epsilon))

    def evaluate(
        self,
        depth_residual_m: np.ndarray | float,
        color_residual_rgb: np.ndarray | float,
        depth_valid: np.ndarray | bool,
    ) -> np.ndarray:
        """Return fitted additive evidence; excluded observations return zero."""
        depth, color, valid = np.broadcast_arrays(
            np.asarray(depth_residual_m, dtype=np.float64),
            np.asarray(color_residual_rgb, dtype=np.float64),
            np.asarray(depth_valid, dtype=bool),
        )
        d0, d1 = self.depth_residual_support_m
        c0, c1 = self.color_support_rgb
        inside = (
            valid & np.isfinite(depth) & np.isfinite(color)
            & (depth >= d0) & (depth <= d1)
            & (color >= c0) & (color <= c1)
        )
        update = inside & (depth < self.occlusion_threshold_m)
        evidence = np.zeros(depth.shape, dtype=np.float64)
        if not np.any(update):
            return evidence
        depth_norm = ndtr(d1 / self.sigma_depth_m) - ndtr(d0 / self.sigma_depth_m)
        color_norm = (
            ndtr(c1 / self.sigma_color_rgb)
            - ndtr(c0 / self.sigma_color_rgb)
        )
        log_gaussian = (
            -np.log(2.0 * np.pi * self.sigma_depth_m * self.sigma_color_rgb)
            - np.log(depth_norm * color_norm)
            - .5 * (
                (depth[update] / self.sigma_depth_m) ** 2
                + (color[update] / self.sigma_color_rgb) ** 2
            )
        )
        log_ratio_gaussian_uniform = log_gaussian - np.log(self.uniform_density)
        evidence[update] = np.logaddexp(
            np.log1p(-self.epsilon) + log_ratio_gaussian_uniform,
            np.log(self.epsilon),
        )
        return evidence
