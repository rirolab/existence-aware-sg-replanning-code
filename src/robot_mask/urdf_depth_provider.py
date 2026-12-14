"""Exact-frame URDF surface projection with an aligned-depth consistency gate."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Mapping

import cv2
import numpy as np

from robot_mask.depth_gate import (
    classify_depth_gate,
    rasterize_point_depth,
    refine_depth_gate,
)
from robot_mask.tf_projection import transform_points


@dataclass(frozen=True)
class DepthGateSettings:
    splat_radius_px: int = 2
    tolerance_m: float = 0.04
    missing_support_radius_px: int = 6
    close_radius_px: int = 2


@dataclass(frozen=True)
class GripperAppearanceSettings:
    enabled: bool = False
    link_prefix: str = "gripper_r_"
    confidence_tolerance_m: float = 0.03
    ab_sigma_threshold: float = 3.0
    min_ab_scale: float = 3.0
    max_ab_scale: float = 10.0
    min_seed_pixels: int = 100
    update_every: int = 5
    model_alpha: float = 0.20


@dataclass(frozen=True)
class UrdfMaskResult:
    mask: np.ndarray
    predicted_depth: np.ndarray
    classes: dict[str, np.ndarray]
    counts: dict[str, int]
    coverage: float
    transform_ms: float
    gate_ms: float
    appearance_ms: float
    total_ms: float


def _validate_settings(
    depth_gate: DepthGateSettings,
    appearance: GripperAppearanceSettings,
):
    if depth_gate.splat_radius_px < 0:
        raise ValueError("splat_radius_px must be non-negative")
    if not np.isfinite(depth_gate.tolerance_m) or depth_gate.tolerance_m <= 0.0:
        raise ValueError("tolerance_m must be positive and finite")
    if depth_gate.missing_support_radius_px < 0 or depth_gate.close_radius_px < 0:
        raise ValueError("depth-gate morphology radii must be non-negative")
    if not appearance.enabled:
        return
    if not str(appearance.link_prefix):
        raise ValueError("gripper appearance link_prefix must not be empty")
    if not (0.0 < appearance.confidence_tolerance_m <= depth_gate.tolerance_m):
        raise ValueError(
            "confidence_tolerance_m must be positive and no greater than tolerance_m"
        )
    if not np.isfinite(appearance.ab_sigma_threshold) or appearance.ab_sigma_threshold <= 0:
        raise ValueError("ab_sigma_threshold must be positive and finite")
    if not (0.0 < appearance.min_ab_scale <= appearance.max_ab_scale):
        raise ValueError("appearance Lab scales must satisfy 0 < min <= max")
    if appearance.min_seed_pixels <= 0 or appearance.update_every <= 0:
        raise ValueError("appearance seed count and update interval must be positive")
    if not (0.0 < appearance.model_alpha <= 1.0):
        raise ValueError("appearance model_alpha must be in (0, 1]")


class UrdfDepthMaskProvider:
    """Generate a CPU robot mask from cached link surfaces and exact-time TFs.

    ROS is intentionally kept outside this class. The caller supplies one rigid
    transform per cached link, making the numerical path deterministic and easy
    to test independently from the live TF transport.
    """

    def __init__(
        self,
        link_points: Mapping[str, np.ndarray],
        projection,
        image_shape,
        *,
        depth_gate: DepthGateSettings | None = None,
        gripper_appearance: GripperAppearanceSettings | None = None,
    ):
        self.depth_gate = depth_gate or DepthGateSettings()
        self.gripper_appearance = gripper_appearance or GripperAppearanceSettings()
        _validate_settings(self.depth_gate, self.gripper_appearance)

        height, width = [int(value) for value in image_shape[:2]]
        if height <= 0 or width <= 0:
            raise ValueError("image_shape must have positive height and width")
        self.image_shape = (height, width)
        self.projection = np.asarray(projection, dtype=np.float64).reshape(3, 4)
        self.link_points = {}
        for link_name, points in link_points.items():
            normalized = np.asarray(points, dtype=np.float32)
            if (
                normalized.ndim != 2
                or normalized.shape[1] != 3
                or not np.isfinite(normalized).all()
            ):
                raise ValueError(f"invalid cached surface points for {link_name}")
            self.link_points[str(link_name)] = normalized
        if not self.link_points:
            raise ValueError("link_points must not be empty")
        self.gripper_link_names = tuple(
            name
            for name in self.link_points
            if name.startswith(self.gripper_appearance.link_prefix)
        )
        if self.gripper_appearance.enabled and not self.gripper_link_names:
            raise ValueError(
                "appearance gate is enabled but no cached gripper links match "
                f"{self.gripper_appearance.link_prefix!r}"
            )
        self._appearance_center_ab = None
        self._appearance_scale_ab = None
        self._appearance_frame = 0

    @property
    def link_names(self) -> tuple[str, ...]:
        return tuple(self.link_points)

    def predict(self, observed_depth, transforms, *, rgb=None) -> UrdfMaskResult:
        started = perf_counter()
        observed = np.asarray(observed_depth, dtype=np.float32)
        if observed.shape != self.image_shape:
            raise ValueError(
                f"depth shape {observed.shape} does not match CameraInfo "
                f"shape {self.image_shape}"
            )
        missing = [name for name in self.link_points if name not in transforms]
        if missing:
            raise ValueError(f"missing link transforms: {missing}")

        transform_started = perf_counter()
        optical_groups = []
        gripper_groups = []
        for link_name, local_points in self.link_points.items():
            translation, quaternion = transforms[link_name]
            optical = transform_points(local_points, translation, quaternion)
            optical_groups.append(optical)
            if link_name in self.gripper_link_names:
                gripper_groups.append(optical)
        optical_points = np.concatenate(optical_groups, axis=0)
        transform_ms = (perf_counter() - transform_started) * 1000.0

        gate_started = perf_counter()
        predicted_depth = rasterize_point_depth(
            optical_points,
            self.projection,
            self.image_shape,
            splat_radius_px=self.depth_gate.splat_radius_px,
        )
        classes = classify_depth_gate(
            predicted_depth,
            observed,
            tolerance_m=self.depth_gate.tolerance_m,
        )
        refine_depth_gate(
            classes,
            missing_support_radius_px=self.depth_gate.missing_support_radius_px,
            close_radius_px=self.depth_gate.close_radius_px,
        )
        gate_ms = (perf_counter() - gate_started) * 1000.0

        appearance_ms = 0.0
        if self.gripper_appearance.enabled:
            appearance_started = perf_counter()
            self._apply_gripper_appearance(
                rgb,
                classes,
                np.concatenate(gripper_groups, axis=0),
            )
            appearance_ms = (perf_counter() - appearance_started) * 1000.0
        else:
            empty = np.zeros(self.image_shape, dtype=bool)
            classes["gated_before_appearance"] = classes["gated"].copy()
            classes["gripper_projected"] = empty.copy()
            classes["appearance_seed"] = empty.copy()
            classes["appearance_target"] = empty.copy()
            classes["appearance_match"] = empty.copy()
            classes["appearance_rejected"] = empty.copy()

        count_keys = (
            "projected",
            "matched",
            "observed_closer",
            "observed_farther",
            "depth_missing",
            "supported_missing",
            "gated_before_appearance",
            "gripper_projected",
            "appearance_seed",
            "appearance_target",
            "appearance_rejected",
            "gated",
        )
        counts = {
            key: int(np.count_nonzero(classes[key])) for key in count_keys
        }
        coverage = counts["gated"] / float(observed.size)
        total_ms = (perf_counter() - started) * 1000.0
        return UrdfMaskResult(
            mask=np.asarray(classes["gated"], dtype=bool),
            predicted_depth=predicted_depth,
            classes=classes,
            counts=counts,
            coverage=coverage,
            transform_ms=transform_ms,
            gate_ms=gate_ms,
            appearance_ms=appearance_ms,
            total_ms=total_ms,
        )

    def _apply_gripper_appearance(self, rgb, classes, gripper_points):
        image = np.asarray(rgb)
        if image.shape != (*self.image_shape, 3):
            raise ValueError(
                f"RGB shape {image.shape} does not match expected "
                f"{(*self.image_shape, 3)}"
            )
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        settings = self.gripper_appearance
        gripper_depth = rasterize_point_depth(
            gripper_points,
            self.projection,
            self.image_shape,
            splat_radius_px=self.depth_gate.splat_radius_px,
        )
        gripper_projected = np.isfinite(gripper_depth) & (gripper_depth > 0.0)
        gated_before = np.asarray(classes["gated"], dtype=bool).copy()
        delta = np.asarray(classes["delta_m"], dtype=np.float32)
        high_confidence = (
            gripper_projected
            & np.isfinite(delta)
            & (np.abs(delta) <= settings.confidence_tolerance_m)
        )
        target = gated_before & gripper_projected & ~high_confidence

        # Prefer clean gripper pixels, then fall back to the accurately aligned
        # arm material when the small fingers do not provide enough depth.
        seed = high_confidence
        if np.count_nonzero(seed) < settings.min_seed_pixels:
            seed = (
                np.asarray(classes["projected"], dtype=bool)
                & np.isfinite(delta)
                & (np.abs(delta) <= settings.confidence_tolerance_m)
            )

        appearance_match = np.zeros(self.image_shape, dtype=bool)
        appearance_rejected = np.zeros(self.image_shape, dtype=bool)
        candidate = seed | target
        self._appearance_frame += 1
        if np.count_nonzero(seed) >= settings.min_seed_pixels and np.any(candidate):
            rows, columns = np.nonzero(candidate)
            y0, y1 = int(rows.min()), int(rows.max()) + 1
            x0, x1 = int(columns.min()), int(columns.max()) + 1
            lab = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_RGB2LAB)
            seed_roi = seed[y0:y1, x0:x1]
            ab = lab[:, :, 1:3].astype(np.float32)

            if (
                self._appearance_center_ab is None
                or (self._appearance_frame - 1) % settings.update_every == 0
            ):
                samples = ab[seed_roi]
                center = np.median(samples, axis=0)
                mad = np.median(np.abs(samples - center), axis=0)
                scale = np.clip(
                    1.4826 * mad,
                    settings.min_ab_scale,
                    settings.max_ab_scale,
                )
                if self._appearance_center_ab is None:
                    self._appearance_center_ab = center
                    self._appearance_scale_ab = scale
                else:
                    alpha = settings.model_alpha
                    self._appearance_center_ab = (
                        (1.0 - alpha) * self._appearance_center_ab + alpha * center
                    )
                    self._appearance_scale_ab = (
                        (1.0 - alpha) * self._appearance_scale_ab + alpha * scale
                    )

            distance = np.sqrt(
                np.sum(
                    ((ab - self._appearance_center_ab) / self._appearance_scale_ab) ** 2,
                    axis=2,
                )
            )
            match_roi = distance <= settings.ab_sigma_threshold
            appearance_match[y0:y1, x0:x1] = match_roi & target[y0:y1, x0:x1]
            appearance_rejected = target & ~appearance_match
            classes["gated"] = gated_before & ~appearance_rejected

        classes["gated_before_appearance"] = gated_before
        classes["gripper_projected"] = gripper_projected
        classes["appearance_seed"] = seed
        classes["appearance_target"] = target
        classes["appearance_match"] = appearance_match
        classes["appearance_rejected"] = appearance_rejected
