"""The original whole-robot URDF depth-gate policy used by EVA frozen objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class RobotBodyOcclusionConfig:
    enabled: bool
    mesh_cache: Path
    link_prefixes: tuple[str, ...]
    splat_radius_px: int
    depth_tolerance_m: float
    missing_support_radius_px: int
    close_radius_px: int
    effective_margin_m: float
    max_tf_age_ms: float
    mask_overlap_hold_ratio: float


@dataclass(frozen=True)
class RobotBodyMaskResult:
    """Raw URDF silhouette and the former robot-frozen effective mask."""

    raw_mask: np.ndarray
    effective_mask: np.ndarray


def load_robot_body_occlusion_config(path: Path | str) -> RobotBodyOcclusionConfig:
    source = Path(path).expanduser().resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    values = payload.get("robot_body_occlusion", {})
    cache = Path(values.get("mesh_cache", ""))
    if not cache.is_absolute():
        cache = (source.parent / cache).resolve()
    prefixes = values.get("link_prefixes")
    if prefixes is None:
        prefixes = (*values.get("arm_link_prefixes", ("arm_r_link",)), *values.get("gripper_link_prefixes", ("gripper_r_",)))
    config = RobotBodyOcclusionConfig(
        enabled=bool(values.get("enabled", True)),
        mesh_cache=cache,
        link_prefixes=tuple(str(value) for value in prefixes),
        splat_radius_px=int(values.get("splat_radius_px", 2)),
        depth_tolerance_m=float(values.get("depth_tolerance_m", 0.04)),
        missing_support_radius_px=int(values.get("missing_support_radius_px", values.get("arm_missing_support_radius_px", 6))),
        close_radius_px=int(values.get("close_radius_px", values.get("arm_close_radius_px", 3))),
        effective_margin_m=float(values.get("effective_margin_m", 0.005)),
        max_tf_age_ms=float(values.get("max_tf_age_ms", 100.0)),
        mask_overlap_hold_ratio=float(values.get("mask_overlap_hold_ratio", 0.03)),
    )
    if (
        not config.link_prefixes
        or config.splat_radius_px < 0
        or config.depth_tolerance_m <= 0.0
        or config.missing_support_radius_px < 0
        or config.close_radius_px < 0
        or config.effective_margin_m < 0.0
        or config.max_tf_age_ms <= 0.0
        or not 0.0 <= config.mask_overlap_hold_ratio <= 1.0
    ):
        raise ValueError("robot body occlusion settings are invalid")
    if config.enabled and not config.mesh_cache.is_file():
        raise FileNotFoundError(f"robot body mesh cache not found: {config.mesh_cache}")
    return config


def mask_overlap_ratio(object_mask: np.ndarray, robot_body_mask: np.ndarray) -> float:
    """Fraction of an object 2-D mask covered by the effective robot mask."""
    object_pixels = np.asarray(object_mask, dtype=bool)
    body_pixels = np.asarray(robot_body_mask, dtype=bool)
    if object_pixels.shape != body_pixels.shape:
        raise ValueError("object and robot body masks must share an image shape")
    return float(np.count_nonzero(object_pixels & body_pixels) / max(1, np.count_nonzero(object_pixels)))


def _load_surface_cache(path: Path, prefixes: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        names = [str(value) for value in data["link_names"].tolist()]
        return {
            name: np.asarray(data[f"points_{index}"], dtype=np.float64)
            for index, name in enumerate(names)
            if any(name.startswith(prefix) for prefix in prefixes)
        }


class RobotBodyOcclusion:
    """Reproduce EVA's whole-robot URDF depth-gate and effective margin."""

    def __init__(self, config: RobotBodyOcclusionConfig):
        self.config = config
        self._points_by_link = (
            _load_surface_cache(config.mesh_cache, config.link_prefixes)
            if config.enabled else {}
        )
        if config.enabled and not self._points_by_link:
            raise ValueError(f"no robot links match {config.link_prefixes!r} in {config.mesh_cache}")

    @property
    def link_names(self) -> tuple[str, ...]:
        return tuple(self._points_by_link)

    def _predicted_depth(self, intrinsics, camera_from_link, shape, *, link_names=None):
        height, width = shape
        predicted = np.full((height, width), np.inf, dtype=np.float32)
        allowed = None if link_names is None else frozenset(link_names)
        for name, local in self._points_by_link.items():
            if allowed is not None and name not in allowed:
                continue
            transform = camera_from_link.get(name)
            if transform is None:
                continue
            points = local @ transform[:3, :3].T + transform[:3, 3]
            valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-6)
            points = points[valid]
            if not len(points):
                continue
            u = np.rint(intrinsics.fx * points[:, 0] / points[:, 2] + intrinsics.cx).astype(np.int64)
            v = np.rint(intrinsics.fy * points[:, 1] / points[:, 2] + intrinsics.cy).astype(np.int64)
            for dy in range(-self.config.splat_radius_px, self.config.splat_radius_px + 1):
                for dx in range(-self.config.splat_radius_px, self.config.splat_radius_px + 1):
                    if dx * dx + dy * dy > self.config.splat_radius_px ** 2:
                        continue
                    x, y = u + dx, v + dy
                    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                    np.minimum.at(predicted, (y[inside], x[inside]), points[inside, 2])
        return predicted

    def _effective_margin(self, raw_mask: np.ndarray, depth: np.ndarray, fx: float) -> np.ndarray:
        """Match EVA's 5 mm depth-aware robot-frozen exclusion margin."""
        if self.config.effective_margin_m == 0.0 or not np.any(raw_mask):
            return raw_mask.copy()
        valid_depth = np.isfinite(depth) & (depth > 0.0)
        if not np.any(valid_depth):
            return raw_mask.copy()
        outside_robot = (~raw_mask).astype(np.uint8)
        distance_px = cv2.distanceTransform(outside_robot, cv2.DIST_L2, 5)
        radius_px = np.zeros(depth.shape, dtype=np.float32)
        radius_px[valid_depth] = self.config.effective_margin_m * float(fx) / depth[valid_depth]
        return raw_mask | (valid_depth & (distance_px <= radius_px))

    def raw_mask_for_links(
        self, depth_m: np.ndarray, intrinsics, camera_from_link: dict[str, np.ndarray], link_names
    ) -> np.ndarray:
        """Return depth-confirmed pixels for an explicit subset of URDF links."""
        depth = np.asarray(depth_m, dtype=np.float32)
        requested = tuple(str(name) for name in link_names)
        unknown = set(requested) - set(self._points_by_link)
        if unknown:
            raise ValueError(f"unknown robot links: {sorted(unknown)}")
        predicted = self._predicted_depth(
            intrinsics, camera_from_link, depth.shape, link_names=requested
        )
        projected = np.isfinite(predicted)
        matched = projected & np.isfinite(depth) & (
            np.abs(depth - predicted) <= self.config.depth_tolerance_m
        )
        missing = projected & ~np.isfinite(depth)
        if self.config.missing_support_radius_px:
            radius = self.config.missing_support_radius_px
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            supported_missing = missing & (cv2.dilate(matched.astype(np.uint8), kernel) > 0)
        else:
            supported_missing = np.zeros_like(missing)
        raw_mask = matched | supported_missing
        if self.config.close_radius_px:
            radius = self.config.close_radius_px
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            raw_mask = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
        raw_mask &= projected
        return raw_mask

    def mask(self, depth_m: np.ndarray, intrinsics, camera_from_link: dict[str, np.ndarray]) -> RobotBodyMaskResult:
        depth = np.asarray(depth_m, dtype=np.float32)
        raw_mask = self.raw_mask_for_links(
            depth, intrinsics, camera_from_link, self.link_names
        )
        return RobotBodyMaskResult(
            raw_mask=raw_mask,
            effective_mask=self._effective_margin(raw_mask, depth, intrinsics.fx),
        )
