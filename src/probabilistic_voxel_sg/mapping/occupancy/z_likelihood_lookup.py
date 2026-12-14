"""Runtime evaluator for the fitted RGB-D residual likelihood table.

The table stores the data-fitted additive log-odds term
``g(Z, V)``.  It intentionally has no map mutation or object-level belief
logic: callers can first use it in shadow mode and inspect its output.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ZLikelihoodLookup:
    """Evaluate ``g(Z,V)`` from a binned empirical likelihood table.

    ``Z = [delta_d_m, delta_c_rgb]``, where ``delta_d_m`` is the signed depth
    residual in metres and ``delta_c_rgb`` is the raw RGB L2 residual.  A
    non-finite measurement, an invalid depth sample, or a
    depth residual at/above the fitted occlusion threshold returns zero.
    Zero means preserve the incoming log-odds belief.
    """

    depth_edges_m: np.ndarray
    color_edges_rgb: np.ndarray
    log_likelihood_ratio: np.ndarray
    occlusion_threshold_m: float

    @classmethod
    def from_npz(cls, path: str | Path) -> "ZLikelihoodLookup":
        """Load and validate a lookup table produced by the offline fitter."""
        source = Path(path)
        with np.load(source, allow_pickle=False) as table:
            required = {
                "depth_edges_m",
                "color_edges_rgb",
                "log_likelihood_ratio",
                "occlusion_threshold_m",
            }
            missing = required.difference(table.files)
            if missing:
                raise ValueError(
                    f"likelihood table is missing required fields: {sorted(missing)}"
                )
            # Explicit unit-bearing keys reject legacy tables instead of
            # silently applying a second conversion to a newly fitted table.
            depth_edges = np.asarray(table["depth_edges_m"], dtype=np.float64)
            color_edges = np.asarray(table["color_edges_rgb"], dtype=np.float64)
            scores = np.asarray(table["log_likelihood_ratio"], dtype=np.float64)
            threshold = float(np.asarray(table["occlusion_threshold_m"]).item())
        cls._validate(depth_edges, color_edges, scores, threshold)
        for value in (depth_edges, color_edges, scores):
            value.setflags(write=False)
        return cls(depth_edges, color_edges, scores, threshold)

    @staticmethod
    def _validate(
        depth_edges_m: np.ndarray,
        color_edges_rgb: np.ndarray,
        scores: np.ndarray,
        threshold_m: float,
    ) -> None:
        if depth_edges_m.ndim != 1 or color_edges_rgb.ndim != 1:
            raise ValueError("likelihood-table bin edges must be one-dimensional")
        if len(depth_edges_m) < 2 or len(color_edges_rgb) < 2:
            raise ValueError("likelihood-table bin edges require at least two values")
        if np.any(~np.isfinite(depth_edges_m)) or np.any(~np.isfinite(color_edges_rgb)):
            raise ValueError("likelihood-table bin edges must be finite")
        if np.any(np.diff(depth_edges_m) <= 0.0) or np.any(np.diff(color_edges_rgb) <= 0.0):
            raise ValueError("likelihood-table bin edges must be strictly increasing")
        expected_shape = (len(depth_edges_m) + 1, len(color_edges_rgb) - 1)
        if scores.shape != expected_shape:
            raise ValueError(
                f"likelihood-table score shape must be {expected_shape}, got {scores.shape}"
            )
        if np.any(~np.isfinite(scores)) or not np.isfinite(threshold_m):
            raise ValueError("likelihood-table scores and threshold must be finite")

    def evaluate(
        self,
        depth_residual_m: np.ndarray | float,
        color_residual_rgb: np.ndarray | float,
        depth_valid: np.ndarray | bool,
    ) -> np.ndarray:
        """Return additive log-odds evidence with the fitted occlusion gate."""
        depth_m, color_rgb, valid = np.broadcast_arrays(
            np.asarray(depth_residual_m, dtype=np.float64),
            np.asarray(color_residual_rgb, dtype=np.float64),
            np.asarray(depth_valid, dtype=bool),
        )
        depth_index = np.digitize(depth_m, self.depth_edges_m, right=False)
        depth_index = np.clip(depth_index, 0, len(self.depth_edges_m))
        color_index = np.digitize(color_rgb, self.color_edges_rgb, right=False) - 1
        color_index = np.clip(color_index, 0, len(self.color_edges_rgb) - 2)
        evidence = self.log_likelihood_ratio[depth_index, color_index]
        update = (
            valid
            & np.isfinite(depth_m)
            & np.isfinite(color_rgb)
            & (depth_m < self.occlusion_threshold_m)
        )
        return np.where(update, evidence, 0.0)
