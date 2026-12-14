"""Startup-only countertop/sink calibration and point feasibility filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from probabilistic_voxel_sg.core import RGBDFrame
from .bbox_height import BBoxTopCalibrator


def _percentiles(value: tuple[float, float], name: str) -> tuple[float, float]:
    lower, upper = (float(item) for item in value)
    if not 0.0 <= lower < upper <= 100.0:
        raise ValueError(f"{name} must contain increasing percentiles")
    return lower, upper


@dataclass(frozen=True)
class WorkspaceCalibrationConfig:
    enabled: bool = True
    detector_box_threshold: float = 0.20
    warmup_frames: int = 5
    sink_min_frames: int = 2
    countertop_label: str = "countertop"
    sink_label: str = "silver sink"
    min_countertop_points: int = 300
    min_sink_points: int = 200
    max_points_per_frame: int = 5000
    plane_ransac_iterations: int = 300
    plane_inlier_threshold_m: float = 0.01
    plane_min_inlier_ratio: float = 0.25
    plane_max_tilt_deg: float = 30.0
    xy_percentiles: tuple[float, float] = (2.0, 98.0)
    structure_aabb_percentiles: tuple[float, float] = (0.0, 100.0)
    countertop_xy_margin_m: float = 0.01
    structure_dbscan_eps_m: float = 0.05
    structure_dbscan_min_samples: int = 4
    sink_z_percentile: float = 2.0
    countertop_min_z_m: float = -0.01

    def validate(self) -> None:
        if not np.isfinite(self.detector_box_threshold) or not 0.0 < self.detector_box_threshold < 1.0:
            raise ValueError("calibration detector_box_threshold must lie in (0, 1)")
        if self.warmup_frames < 1 or self.sink_min_frames < 1:
            raise ValueError("workspace warmup frame counts must be positive")
        if self.min_countertop_points < 3 or self.min_sink_points < 1:
            raise ValueError("workspace point counts must be positive")
        if self.max_points_per_frame < 1:
            raise ValueError("workspace max_points_per_frame must be positive")
        if self.plane_ransac_iterations < 1 or self.plane_inlier_threshold_m <= 0.0:
            raise ValueError("workspace RANSAC iterations and inlier threshold must be positive")
        if not 0.0 < self.plane_min_inlier_ratio <= 1.0:
            raise ValueError("workspace plane minimum inlier ratio must lie in (0, 1]")
        if not 0.0 <= self.plane_max_tilt_deg < 90.0:
            raise ValueError("workspace plane maximum tilt must lie in [0, 90)")
        if not str(self.countertop_label).strip() or not str(self.sink_label).strip():
            raise ValueError("workspace labels must be non-empty")
        _percentiles(self.xy_percentiles, "xy_percentiles")
        _percentiles(
            self.structure_aabb_percentiles, "structure_aabb_percentiles"
        )
        if not np.isfinite(self.countertop_xy_margin_m) or self.countertop_xy_margin_m < 0.0:
            raise ValueError("countertop XY margin must be finite and non-negative")
        if not np.isfinite(self.structure_dbscan_eps_m) or self.structure_dbscan_eps_m <= 0.0:
            raise ValueError("structure DBSCAN eps must be positive and finite")
        if self.structure_dbscan_min_samples < 1:
            raise ValueError("structure DBSCAN min samples must be positive")
        if not 0.0 <= float(self.sink_z_percentile) < 50.0:
            raise ValueError("sink_z_percentile must lie in [0, 50)")
        if not np.isfinite(self.countertop_min_z_m) or self.countertop_min_z_m >= 0.0:
            raise ValueError("countertop_min_z_m must be finite and below zero")


def load_workspace_calibration_config(path: str | Path) -> WorkspaceCalibrationConfig:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - deployment dependency
        raise ImportError("PyYAML is required for workspace calibration config") from error
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("workspace_calibration"), dict):
        raise ValueError("workspace config must contain workspace_calibration")
    values = payload["workspace_calibration"]
    config = WorkspaceCalibrationConfig(
        enabled=bool(values.get("enabled", True)),
        detector_box_threshold=float(values.get("detector_box_threshold", 0.20)),
        warmup_frames=int(values.get("warmup_frames", 5)),
        sink_min_frames=int(values.get("sink_min_frames", 2)),
        countertop_label=str(values.get("countertop_label", "countertop")),
        sink_label=str(values.get("sink_label", "silver sink")),
        min_countertop_points=int(values.get("min_countertop_points", 300)),
        min_sink_points=int(values.get("min_sink_points", 200)),
        max_points_per_frame=int(values.get("max_points_per_frame", 5000)),
        plane_ransac_iterations=int(values.get("plane_ransac_iterations", 300)),
        plane_inlier_threshold_m=float(values.get("plane_inlier_threshold_m", 0.01)),
        plane_min_inlier_ratio=float(values.get("plane_min_inlier_ratio", 0.25)),
        plane_max_tilt_deg=float(values.get("plane_max_tilt_deg", 30.0)),
        xy_percentiles=tuple(float(item) for item in values.get("xy_percentiles", (2.0, 98.0))),
        structure_aabb_percentiles=tuple(
            float(item) for item in values.get(
                "structure_aabb_percentiles", (0.0, 100.0)
            )
        ),
        countertop_xy_margin_m=float(values.get("countertop_xy_margin_m", 0.01)),
        structure_dbscan_eps_m=float(values.get("structure_dbscan_eps_m", 0.05)),
        structure_dbscan_min_samples=int(values.get("structure_dbscan_min_samples", 4)),
        sink_z_percentile=float(values.get("sink_z_percentile", 2.0)),
        countertop_min_z_m=float(values.get("countertop_min_z_m", -0.01)),
    )
    config.validate()
    return config


@dataclass(frozen=True)
class WorkspaceModel:
    """Immutable countertop frame and optional sink volume in world coordinates."""

    origin_world_m: np.ndarray
    axes_world: np.ndarray
    countertop_xy_bounds_m: tuple[np.ndarray, np.ndarray]
    countertop_min_z_m: float
    sink_xy_bounds_m: tuple[np.ndarray, np.ndarray] | None
    sink_min_z_m: float | None
    countertop_normal_world: np.ndarray | None = None
    countertop_plane_inlier_ratio: float | None = None
    countertop_image_support_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin_world_m, dtype=np.float64)
        axes = np.asarray(self.axes_world, dtype=np.float64)
        lower, upper = (np.asarray(item, dtype=np.float64) for item in self.countertop_xy_bounds_m)
        if origin.shape != (3,) or axes.shape != (3, 3):
            raise ValueError("workspace origin and axes must be 3D")
        if not np.isfinite(origin).all() or not np.isfinite(axes).all() or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
            raise ValueError("workspace transform must be finite orthonormal")
        if lower.shape != (2,) or upper.shape != (2,) or np.any(upper <= lower):
            raise ValueError("countertop XY bounds must be increasing")
        if self.sink_xy_bounds_m is None:
            if self.sink_min_z_m is not None:
                raise ValueError("sink min z requires sink bounds")
        else:
            sink_lower, sink_upper = (np.asarray(item, dtype=np.float64) for item in self.sink_xy_bounds_m)
            if sink_lower.shape != (2,) or sink_upper.shape != (2,) or np.any(sink_upper <= sink_lower):
                raise ValueError("sink XY bounds must be increasing")
            if self.sink_min_z_m is None or not np.isfinite(float(self.sink_min_z_m)):
                raise ValueError("sink bounds require finite sink_min_z_m")
            sink_lower.setflags(write=False); sink_upper.setflags(write=False)
            object.__setattr__(self, "sink_xy_bounds_m", (sink_lower, sink_upper))
        image_support = self.countertop_image_support_mask
        if image_support is not None:
            image_support = np.asarray(image_support, dtype=bool)
            if image_support.ndim != 2 or not image_support.size:
                raise ValueError("countertop image support must be a non-empty 2D mask")
            image_support.setflags(write=False)
            object.__setattr__(self, "countertop_image_support_mask", image_support)
        origin.setflags(write=False); axes.setflags(write=False); lower.setflags(write=False); upper.setflags(write=False)
        object.__setattr__(self, "origin_world_m", origin)
        object.__setattr__(self, "axes_world", axes)
        object.__setattr__(self, "countertop_xy_bounds_m", (lower, upper))

    def to_countertop(self, points_world_m: np.ndarray) -> np.ndarray:
        points = np.asarray(points_world_m, dtype=np.float64)
        if points.ndim != 2 or points.shape[1:] != (3,):
            raise ValueError("points_world_m must be Nx3")
        return (points - self.origin_world_m) @ self.axes_world

    def to_dict(self) -> dict[str, object]:
        return {
            "origin_world_m": self.origin_world_m.tolist(),
            "axes_world": self.axes_world.tolist(),
            "countertop_xy_bounds_m": [item.tolist() for item in self.countertop_xy_bounds_m],
            "countertop_z_range_m": [float(self.countertop_min_z_m), 0.0],
            "countertop_normal_world": (
                None if self.countertop_normal_world is None
                else np.asarray(self.countertop_normal_world).tolist()
            ),
            "countertop_plane_inlier_ratio": self.countertop_plane_inlier_ratio,
            "sink_xy_bounds_m": None if self.sink_xy_bounds_m is None else [item.tolist() for item in self.sink_xy_bounds_m],
            "sink_min_z_m": self.sink_min_z_m,
            "countertop_image_support_shape": (
                None if self.countertop_image_support_mask is None
                else list(self.countertop_image_support_mask.shape)
            ),
        }


@dataclass(frozen=True)
class WorkspacePointFilterResult:
    kept_indices: np.ndarray
    countertop_removed_count: int
    sink_removed_count: int


def filter_workspace_points(
    points_world_m: np.ndarray,
    model: WorkspaceModel,
    *,
    pixels_uv: np.ndarray | None = None,
) -> WorkspacePointFilterResult:
    """Drop only points physically below the locked countertop or sink floor."""

    points = np.asarray(points_world_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world_m must be Nx3")
    if pixels_uv is not None and np.asarray(pixels_uv).shape != (len(points), 2):
        raise ValueError("pixels_uv must have shape Nx2 matching points_world_m")
    local = model.to_countertop(points)
    inside_sink = np.zeros(len(points), dtype=bool)
    sink_removed = np.zeros(len(points), dtype=bool)
    if model.sink_xy_bounds_m is not None:
        sink_lower, sink_upper = model.sink_xy_bounds_m
        inside_sink = np.all((local[:, :2] >= sink_lower) & (local[:, :2] <= sink_upper), axis=1)
        sink_removed = inside_sink & (local[:, 2] < float(model.sink_min_z_m))
    # A point below the calibrated countertop cannot belong to an object in
    # this countertop workspace.  Do not limit this to a 3-D XY box: a bad
    # depth reading corrupts XY together with height, exactly as with rattan.
    countertop_removed = ~inside_sink & (local[:, 2] < float(model.countertop_min_z_m))
    removed = sink_removed | countertop_removed
    return WorkspacePointFilterResult(
        kept_indices=np.flatnonzero(~removed).astype(np.int64, copy=False),
        countertop_removed_count=int(np.count_nonzero(countertop_removed)),
        sink_removed_count=int(np.count_nonzero(sink_removed)),
    )


def _sample(points: np.ndarray, limit: int) -> np.ndarray:
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit, dtype=np.int64)]


def _fill_enclosed_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Treat objects lying on the detected countertop as countertop support."""

    try:
        import cv2
    except ImportError:  # pragma: no cover - OpenCV is a runtime dependency
        return np.asarray(mask, dtype=bool)
    binary = np.asarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, color=1, thickness=cv2.FILLED)
    return filled.astype(bool)


def _voxel_unique(points_world_m: np.ndarray, voxel_size_m: float) -> np.ndarray:
    """Keep one real calibrated point per display voxel."""

    points = np.asarray(points_world_m, dtype=np.float64)
    if not len(points):
        return np.empty((0, 3), dtype=np.float64)
    keys = np.floor(points / float(voxel_size_m)).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(indices)]


def _largest_dbscan_cluster(
    points_world_m: np.ndarray,
    *,
    eps_m: float,
    min_samples: int,
) -> np.ndarray:
    """Return the largest density-connected component with exact radius queries."""

    points = np.asarray(points_world_m, dtype=np.float64)
    if not len(points):
        return points.copy()
    eps = float(eps_m)
    minimum = int(min_samples)
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
        raise ValueError("points_world_m must contain finite Nx3 points")
    if not np.isfinite(eps) or eps <= 0.0 or minimum < 1:
        raise ValueError("DBSCAN eps and min_samples must be positive")

    tree = cKDTree(points)
    # Include radius-boundary candidates, then apply the original squared-
    # distance comparison. No approximate search or point subsampling.
    radius = np.nextafter(eps, np.inf)
    eps_squared = eps * eps

    def neighbors(index: int) -> np.ndarray:
        candidates = tree.query_ball_point(points[index], radius, return_sorted=True)
        candidate_indices = np.asarray(candidates, dtype=np.int64)
        delta = points[candidate_indices] - points[index]
        inside = np.einsum("ij,ij->i", delta, delta) <= eps_squared
        return candidate_indices[inside]

    unvisited = -2
    noise = -1
    labels = np.full(len(points), unvisited, dtype=np.int64)
    cluster_id = 0
    for seed in range(len(points)):
        if labels[seed] != unvisited:
            continue
        seed_neighbors = neighbors(seed)
        if len(seed_neighbors) < minimum:
            labels[seed] = noise
            continue
        labels[seed] = cluster_id
        queue = seed_neighbors.tolist()
        queued = np.zeros(len(points), dtype=bool)
        queued[seed_neighbors] = True
        cursor = 0
        while cursor < len(queue):
            candidate = queue[cursor]
            cursor += 1
            if labels[candidate] == unvisited:
                candidate_neighbors = neighbors(candidate)
                if len(candidate_neighbors) >= minimum:
                    new_neighbors = candidate_neighbors[~queued[candidate_neighbors]]
                    queued[new_neighbors] = True
                    queue.extend(new_neighbors.tolist())
            if labels[candidate] < 0:
                labels[candidate] = cluster_id
        cluster_id += 1

    if cluster_id == 0:
        return points.copy()
    counts = np.bincount(labels[labels >= 0], minlength=cluster_id)
    return points[labels == int(np.argmax(counts))]


def _rectangular_plane_points(
    model: "WorkspaceModel",
    bounds_xy_m: tuple[np.ndarray, np.ndarray],
    z_m: float,
    voxel_size_m: float,
) -> np.ndarray:
    """Create a clean fixed-grid surface in the calibrated countertop frame."""

    lower, upper = (np.asarray(value, dtype=np.float64) for value in bounds_xy_m)
    x = np.arange(lower[0], upper[0] + 0.5 * voxel_size_m, voxel_size_m)
    y = np.arange(lower[1], upper[1] + 0.5 * voxel_size_m, voxel_size_m)
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    local = np.column_stack((
        grid_x.ravel(), grid_y.ravel(),
        np.full(grid_x.size, float(z_m), dtype=np.float64),
    ))
    return model.origin_world_m + local @ model.axes_world.T


def _points_from_mask(
    frame: RGBDFrame,
    mask: np.ndarray,
) -> np.ndarray:
    selected = np.asarray(mask, dtype=bool) & frame.valid_depth_mask
    rows, columns = np.nonzero(selected)
    if not len(rows):
        return np.empty((0, 3), dtype=np.float64)
    depth = frame.depth_m[rows, columns].astype(np.float64)
    camera = np.column_stack((
        (columns - frame.intrinsics.cx) * depth / frame.intrinsics.fx,
        (rows - frame.intrinsics.cy) * depth / frame.intrinsics.fy,
        depth,
    ))
    return camera @ frame.pose.rotation.T + frame.pose.translation


def _pixel_bounds(mask: np.ndarray) -> list[int] | None:
    rows, columns = np.nonzero(np.asarray(mask, dtype=bool))
    if not len(rows):
        return None
    return [
        int(np.min(columns)), int(np.min(rows)),
        int(np.max(columns)) + 1, int(np.max(rows)) + 1,
    ]


def _point_bounds(points: np.ndarray) -> dict[str, list[float]] | None:
    values = np.asarray(points, dtype=np.float64)
    if not len(values):
        return None
    minimum = np.min(values, axis=0)
    maximum = np.max(values, axis=0)
    return {
        "min_xyz": minimum.tolist(),
        "max_xyz": maximum.tolist(),
        "extent_xyz": (maximum - minimum).tolist(),
    }


def _axes_from_normal(normal: np.ndarray) -> np.ndarray:
    z_axis = np.asarray(normal, dtype=np.float64)
    z_axis /= np.linalg.norm(z_axis)
    reference = np.asarray([1.0, 0.0, 0.0])
    x_axis = reference - np.dot(reference, z_axis) * z_axis
    if np.linalg.norm(x_axis) < 1e-6:
        reference = np.asarray([0.0, 1.0, 0.0])
        x_axis = reference - np.dot(reference, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def _ransac_plane(
    points: np.ndarray,
    *,
    iterations: int,
    threshold_m: float,
    expected_normal: np.ndarray,
    max_tilt_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of the baseline countertop RANSAC with a world-up angle gate."""

    samples = np.asarray(points, dtype=np.float64)
    if len(samples) < 3:
        raise ValueError("at least three points are required for plane fitting")
    expected = np.asarray(expected_normal, dtype=np.float64)
    expected /= np.linalg.norm(expected) + 1e-12
    minimum_alignment = float(np.cos(np.radians(max_tilt_deg)))
    rng = np.random.default_rng(0)
    best: tuple[int, np.ndarray, np.ndarray] | None = None
    for _ in range(iterations):
        p0, p1, p2 = samples[rng.choice(len(samples), 3, replace=False)]
        normal = np.cross(p1 - p0, p2 - p0)
        magnitude = float(np.linalg.norm(normal))
        if magnitude < 1e-9:
            continue
        normal /= magnitude
        if abs(float(np.dot(normal, expected))) < minimum_alignment:
            continue
        inliers = np.abs((samples - p0) @ normal) < threshold_m
        candidate = (int(np.count_nonzero(inliers)), normal, inliers)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        raise ValueError("no horizontal countertop plane found")
    _, _, inliers = best
    inlier_points = samples[inliers]
    center = np.mean(inlier_points, axis=0)
    _, _, vectors = np.linalg.svd(inlier_points - center, full_matrices=False)
    normal = vectors[-1]
    normal /= np.linalg.norm(normal) + 1e-12
    return normal, np.abs((samples - center) @ normal) < threshold_m


class WorkspaceCalibrator:
    """Collect startup structural masks, then lock one immutable workspace model."""

    def __init__(
        self,
        config: WorkspaceCalibrationConfig,
        *,
        structural_labels: tuple[str, ...] = (),
        sink_enabled: bool = True,
    ) -> None:
        config.validate()
        self.config = config
        self.sink_enabled = bool(sink_enabled)
        excluded_labels = {config.countertop_label}
        if self.sink_enabled:
            excluded_labels.add(config.sink_label)
        self._countertop_samples: list[np.ndarray] = []
        self._countertop_surface_samples: list[np.ndarray] = []
        self._countertop_masks: list[np.ndarray] = []
        self._sink_samples: list[np.ndarray] = []
        self._sink_surface_samples: list[np.ndarray] = []
        self._structural_labels = tuple(
            label for label in dict.fromkeys(str(item).strip() for item in structural_labels)
            if label and label not in excluded_labels
        )
        self._structural_samples: dict[str, list[np.ndarray]] = {
            label: [] for label in self._structural_labels
        }
        self._bbox_top_calibrators: dict[str, BBoxTopCalibrator] = {}
        self._camera_positions: list[np.ndarray] = []
        self._structural_cluster_counts: dict[str, tuple[int, int]] = {}
        self._structural_workspace_filter_counts: dict[str, tuple[int, int]] = {}
        self._structural_stage_bounds: dict[str, dict[str, object]] = {}
        self._depth_support_frames: dict[str, list[dict[str, object]]] = {}
        # Keep the decision for the most recent calibration frame visible in
        # live status.  Previously a missing mask was indistinguishable from
        # a mask rejected for invalid depth or a rejected plane fit.
        self._last_frame_diagnostics: dict[str, object] = {}
        self._rejection_counts: dict[str, dict[str, int]] = {}
        self._last_finalize_error: str | None = None
        self._locked_countertop_observation_count: int | None = None
        self._locked_sink_observation_count: int | None = None
        self.model: WorkspaceModel | None = None
        self.frames_seen = 0

    @property
    def ready(self) -> bool:
        return not self.config.enabled or self.model is not None

    @property
    def countertop_observation_count(self) -> int:
        return (
            len(self._countertop_samples)
            if self._locked_countertop_observation_count is None
            else self._locked_countertop_observation_count
        )

    @property
    def sink_observation_count(self) -> int:
        return (
            len(self._sink_samples)
            if self._locked_sink_observation_count is None
            else self._locked_sink_observation_count
        )

    @property
    def surface_points_released(self) -> bool:
        return self._locked_countertop_observation_count is not None

    @property
    def fixed_structure_labels(self) -> tuple[str, ...]:
        """Scene structures using the common countertop-fixed geometry path."""

        return self._structural_labels

    @property
    def calibration_labels(self) -> tuple[str, ...]:
        """Labels whose masks are collected during startup calibration."""

        labels = [self.config.countertop_label]
        if self.sink_enabled:
            labels.append(self.config.sink_label)
        labels.extend(self._structural_labels)
        return tuple(dict.fromkeys(labels))

    def update(
        self,
        frame: RGBDFrame,
        masks_by_label: dict[str, np.ndarray],
        *,
        detector_scores_by_label: dict[str, float] | None = None,
        movable_exclusion_mask: np.ndarray | None = None,
    ) -> WorkspaceModel | None:
        if not self.config.enabled or self.model is not None:
            return self.model
        self.frames_seen += 1
        scores = detector_scores_by_label or {}
        self._last_frame_diagnostics = {
            "frame_index": int(self.frames_seen),
            "received_labels": sorted(str(label) for label in masks_by_label),
            "targets": {},
        }
        countertop = masks_by_label.get(self.config.countertop_label)
        countertop_diagnostic = self._mask_diagnostic(
            self.config.countertop_label,
            countertop,
            frame,
            minimum_points=self.config.min_countertop_points,
            detector_score=scores.get(self.config.countertop_label),
        )
        self._last_frame_diagnostics["targets"][self.config.countertop_label] = countertop_diagnostic
        if countertop_diagnostic["accepted"]:
            points = _points_from_mask(frame, countertop)
            self._countertop_samples.append(_sample(points, self.config.max_points_per_frame))
            self._countertop_masks.append(np.asarray(countertop, dtype=bool).copy())
            self._camera_positions.append(frame.pose.translation.copy())
        if self.sink_enabled:
            sink = masks_by_label.get(self.config.sink_label)
            sink_diagnostic = self._mask_diagnostic(
                self.config.sink_label,
                sink,
                frame,
                minimum_points=self.config.min_sink_points,
                detector_score=scores.get(self.config.sink_label),
            )
            self._last_frame_diagnostics["targets"][self.config.sink_label] = sink_diagnostic
            if sink_diagnostic["accepted"]:
                points = _points_from_mask(frame, sink)
                self._sink_samples.append(_sample(points, self.config.max_points_per_frame))
        for label in self._structural_labels:
            mask = masks_by_label.get(label)
            if mask is None:
                continue
            self._record_depth_support(label, mask, frame)
            points = _points_from_mask(frame, mask)
            # Raw samples remain untouched. Only a separate top estimate uses
            # visible structure pixels after subtracting movable occluders.
            if movable_exclusion_mask is not None:
                overlap = np.any(mask & movable_exclusion_mask)
                if overlap or label in self._bbox_top_calibrators:
                    top = self._bbox_top_calibrators.setdefault(label, BBoxTopCalibrator())
                    clean = _points_from_mask(frame, mask & ~movable_exclusion_mask)
                    top.observe(clean[:, 2], len(points))
            if len(points) >= self.config.min_countertop_points:
                self._structural_samples[label].append(
                    _sample(points, self.config.max_points_per_frame)
                )
        if len(self._countertop_samples) >= self.config.warmup_frames:
            if any(not top.ready for top in self._bbox_top_calibrators.values()):
                # Do not lock contaminated geometry when subtraction leaves too
                # little support. Bound startup memory while awaiting a clear view.
                for samples in (self._countertop_samples, self._countertop_masks,
                                self._sink_samples, self._camera_positions,
                                *self._structural_samples.values()):
                    del samples[:-self.config.warmup_frames]
                return None
            try:
                self._finalize()
                self._last_finalize_error = None
            except ValueError as error:
                # Match the baseline behaviour: a bad startup view must not
                # lock a wrong plane or terminate mapping.  Discard that
                # calibration attempt and collect a fresh short window.
                self._last_finalize_error = str(error)
                self._bbox_top_calibrators.clear()
                self._record_rejection(self.config.countertop_label, "plane_fit_rejected")
                self._countertop_samples.clear()
                self._countertop_masks.clear()
                self._sink_samples.clear()
                self._sink_surface_samples.clear()
                self._camera_positions.clear()
        return self.model

    def bbox_top_height(self, label: str) -> float | None:
        top = self._bbox_top_calibrators.get(label)
        return None if top is None else top.upper_m

    def bbox_top_status(self, label: str) -> dict:
        top = self._bbox_top_calibrators.get(label)
        return {"state": "not_required", "upper_m": None} if top is None else top.status()

    def _mask_diagnostic(
        self,
        label: str,
        mask: np.ndarray | None,
        frame: RGBDFrame,
        *,
        minimum_points: int,
        detector_score: float | None,
    ) -> dict[str, object]:
        """Evaluate one calibration candidate and preserve why it was skipped."""

        diagnostic: dict[str, object] = {
            "mask_present": mask is not None,
            "detector_score": (
                None if detector_score is None else float(detector_score)
            ),
            "minimum_valid_depth_points": int(minimum_points),
            "mask_pixels": 0,
            "valid_depth_points": 0,
            "valid_depth_fraction": 0.0,
            "accepted": False,
            "reason": "missing_mask",
        }
        if mask is None:
            self._record_rejection(label, "missing_mask")
            return diagnostic
        support = self._record_depth_support(label, mask, frame)
        valid_points = int(support["valid_depth_pixels"])
        diagnostic.update({
            "mask_pixels": int(support["mask_pixels"]),
            "valid_depth_points": valid_points,
            "valid_depth_fraction": float(support["valid_depth_fraction"]),
        })
        if valid_points < minimum_points:
            diagnostic["reason"] = "too_few_valid_depth_points"
            self._record_rejection(label, "too_few_valid_depth_points")
            return diagnostic
        diagnostic["accepted"] = True
        diagnostic["reason"] = "accepted"
        return diagnostic

    def _record_rejection(self, label: str, reason: str) -> None:
        counts = self._rejection_counts.setdefault(label, {})
        counts[reason] = int(counts.get(reason, 0)) + 1

    def _record_depth_support(
        self, label: str, mask: np.ndarray, frame: RGBDFrame
    ) -> dict[str, object]:
        object_mask = np.asarray(mask, dtype=bool)
        supported = object_mask & frame.valid_depth_mask
        mask_pixels = int(np.count_nonzero(object_mask))
        valid_pixels = int(np.count_nonzero(supported))
        entry = {
            "frame_index": int(self.frames_seen),
            "mask_pixels": mask_pixels,
            "valid_depth_pixels": valid_pixels,
            "valid_depth_fraction": (
                float(valid_pixels / mask_pixels) if mask_pixels else 0.0
            ),
            "mask_bbox_xyxy": _pixel_bounds(object_mask),
            "valid_depth_bbox_xyxy": _pixel_bounds(supported),
        }
        self._depth_support_frames.setdefault(label, []).append(entry)
        return entry

    def _finalize(self) -> None:
        points = np.concatenate(self._countertop_samples, axis=0)
        camera = np.mean(np.stack(self._camera_positions), axis=0)
        normal, inliers = _ransac_plane(
            points,
            iterations=self.config.plane_ransac_iterations,
            threshold_m=self.config.plane_inlier_threshold_m,
            expected_normal=np.asarray([0.0, 0.0, 1.0]),
            max_tilt_deg=self.config.plane_max_tilt_deg,
        )
        inlier_ratio = float(np.mean(inliers))
        if inlier_ratio < self.config.plane_min_inlier_ratio:
            raise ValueError(
                f"countertop plane is weak: inlier_ratio={inlier_ratio:.3f}"
            )
        points = points[inliers]
        center = np.mean(points, axis=0)
        if np.dot(normal, camera - center) < 0.0:
            normal = -normal
        axes = _axes_from_normal(normal)
        local = (points - center) @ axes
        lower_percentile, upper_percentile = _percentiles(self.config.xy_percentiles, "xy_percentiles")
        margin = float(self.config.countertop_xy_margin_m)
        counter_bounds = (
            np.percentile(local[:, :2], lower_percentile, axis=0) - margin,
            np.percentile(local[:, :2], upper_percentile, axis=0) + margin,
        )
        counter_inside = np.all(
            (local[:, :2] >= counter_bounds[0])
            & (local[:, :2] <= counter_bounds[1]),
            axis=1,
        )
        points = points[counter_inside]
        sink_bounds = None
        sink_min_z = None
        sink_surface = np.empty((0, 3), dtype=np.float64)
        if len(self._sink_samples) >= self.config.sink_min_frames:
            sink_points = np.concatenate(self._sink_samples, axis=0)
            sink_local = (sink_points - center) @ axes
            if len(sink_points) >= self.config.min_sink_points:
                raw_sink_lower = np.percentile(
                    sink_local[:, :2], lower_percentile, axis=0
                )
                raw_sink_upper = np.percentile(
                    sink_local[:, :2], upper_percentile, axis=0
                )
                bounded_sink_lower = np.maximum(raw_sink_lower, counter_bounds[0])
                bounded_sink_upper = np.minimum(raw_sink_upper, counter_bounds[1])
                if np.all(bounded_sink_upper > bounded_sink_lower):
                    sink_bounds = (bounded_sink_lower, bounded_sink_upper)
                    sink_min_z = float(np.percentile(
                        sink_local[:, 2], self.config.sink_z_percentile
                    ))
                    # Keep the observed basin slab. Its robust AABB is intersected
                    # with the countertop only after percentile estimation.
                    sink_surface = sink_points[
                        (sink_local[:, 2] >= sink_min_z)
                        & (sink_local[:, 2] <= 0.0)
                    ]
        image_support = None
        if self._countertop_masks:
            mask_shape = self._countertop_masks[0].shape
            compatible_masks = [mask for mask in self._countertop_masks if mask.shape == mask_shape]
            if compatible_masks:
                image_support = _fill_enclosed_mask_holes(
                    np.logical_or.reduce(compatible_masks)
                )
        self.model = WorkspaceModel(
            origin_world_m=center,
            axes_world=axes,
            countertop_xy_bounds_m=counter_bounds,
            countertop_min_z_m=self.config.countertop_min_z_m,
            sink_xy_bounds_m=sink_bounds,
            sink_min_z_m=sink_min_z,
            countertop_normal_world=normal,
            countertop_plane_inlier_ratio=inlier_ratio,
            countertop_image_support_mask=image_support,
        )
        # Publish the same observed, voxelized RGB-D surface representation as
        # shelf/fridge.  The plane remains only a support-coordinate model for
        # filtering and relations; it is not a fake rectangular visual mesh.
        self._countertop_surface_samples = [points]
        self._sink_surface_samples = [sink_surface] if len(sink_surface) else []
        # Generic fixed structures reject under-counter depth tails before
        # DBSCAN. Their XY samples stay intact until runtime computes a robust
        # AABB and intersects only that box with the calibrated countertop.
        # Sink keeps its own lower slab.
        for label, samples in self._structural_samples.items():
            if not samples:
                continue
            structure_points = np.concatenate(samples, axis=0)
            self._structural_stage_bounds.setdefault(label, {})["raw"] = (
                _point_bounds(structure_points)
            )
            structure_local = self.model.to_countertop(structure_points)
            kept = structure_points[
                structure_local[:, 2] >= float(self.model.countertop_min_z_m)
            ]
            self._structural_samples[label] = [kept] if len(kept) else []
            self._structural_stage_bounds[label]["z_filtered"] = _point_bounds(kept)
            self._structural_workspace_filter_counts[label] = (
                len(structure_points), len(kept)
            )
        for label in self._structural_labels:
            samples = self._structural_samples.get(label, [])
            if not samples:
                continue
            structure_points = np.concatenate(samples, axis=0)
            clustered = _largest_dbscan_cluster(
                structure_points,
                eps_m=self.config.structure_dbscan_eps_m,
                min_samples=self.config.structure_dbscan_min_samples,
            )
            self._structural_samples[label] = [clustered]
            self._structural_stage_bounds[label]["dbscan"] = _point_bounds(clustered)
            self._structural_cluster_counts[label] = (
                len(structure_points), len(clustered)
            )

    def structural_surface_points(self, voxel_size_m: float) -> dict[str, np.ndarray]:
        """Return clean calibrated work surfaces plus sampled fixed structures."""

        if self.model is None:
            return {}
        surfaces: dict[str, np.ndarray] = {}
        if self._countertop_surface_samples:
            surfaces["countertop"] = np.concatenate(self._countertop_surface_samples)
        if self._sink_surface_samples:
            surfaces["silver sink"] = np.concatenate(self._sink_surface_samples)
        surfaces.update({
            label: np.concatenate(samples, axis=0)
            for label, samples in self._structural_samples.items() if samples
        })
        return {
            label: _voxel_unique(points, voxel_size_m)
            for label, points in surfaces.items() if len(points)
        }

    def release_surface_points(self) -> None:
        """Discard startup samples after the runtime caches fixed geometry."""

        if self.model is None:
            raise RuntimeError("workspace geometry cannot be released before READY")
        if self._locked_countertop_observation_count is None:
            self._locked_countertop_observation_count = len(
                self._countertop_samples
            )
            self._locked_sink_observation_count = len(self._sink_samples)
        self._countertop_samples.clear()
        self._countertop_surface_samples.clear()
        self._countertop_masks.clear()
        self._sink_samples.clear()
        self._sink_surface_samples.clear()
        self._camera_positions.clear()
        for samples in self._structural_samples.values():
            samples.clear()

    def status(self) -> dict[str, object]:
        return {
            "enabled": self.config.enabled,
            "state": "READY" if self.ready else "CALIBRATING",
            "frames_seen": self.frames_seen,
            "bbox_top_calibration": {
                label: top.status() for label, top in self._bbox_top_calibrators.items()
            },
            "countertop_observation_count": self.countertop_observation_count,
            "countertop_required_observations": self.config.warmup_frames,
            "sink_enabled": self.sink_enabled,
            "sink_observation_count": self.sink_observation_count,
            "sink_required_observations": self.config.sink_min_frames,
            "sink_ready": bool(self.model is not None and self.model.sink_min_z_m is not None),
            "surface_points_released": self.surface_points_released,
            "structure_dbscan_counts": {
                label: {"input": before, "kept": after}
                for label, (before, after) in self._structural_cluster_counts.items()
            },
            "structure_workspace_filter_counts": {
                label: {"input": before, "kept": after}
                for label, (before, after) in
                self._structural_workspace_filter_counts.items()
            },
            "structure_stage_bounds": self._structural_stage_bounds,
            "depth_support_frames": self._depth_support_frames,
            "last_frame_diagnostics": self._last_frame_diagnostics,
            "rejection_counts": self._rejection_counts,
            "last_finalize_error": self._last_finalize_error,
            "model": None if self.model is None else self.model.to_dict(),
        }
