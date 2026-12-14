"""Sparse object-coordinate submaps for independently movable geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probabilistic_voxel_sg.core import RGBDFrame
from probabilistic_voxel_sg.mapping.occupancy import (
    depth_observation_probabilities,
    project_old_map_to_depth,
)
from probabilistic_voxel_sg.mapping.occupancy.voxel_object_decision import voxel_votes_to_object_evidence
from probabilistic_voxel_sg.mapping.voxel import probability_to_log_odds


def _rigid_transform(value: np.ndarray, name: str) -> np.ndarray:
    transform = np.array(value, dtype=np.float64, copy=True)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7):
        raise ValueError(f"{name} must be homogeneous")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError(f"{name} rotation must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError(f"{name} rotation must have determinant +1")
    transform.setflags(write=False)
    return transform


def _point_rows(value: np.ndarray, name: str, dtype: np.dtype) -> np.ndarray:
    rows = np.array(value, dtype=dtype, copy=True)
    if rows.ndim != 2 or rows.shape[1:] != (3,):
        raise ValueError(f"{name} must have shape (N, 3)")
    return rows


def _group_reference_indices(
    points_object: np.ndarray,
    inverse: np.ndarray,
    counts: np.ndarray,
    selected_rows: np.ndarray,
) -> dict[int, int]:
    """Pick one measured point/color pair per new cell without N scans.

    Stable grouping preserves the old point order within each cell, including
    centroid summation and first-point tie breaking. Existing reference pairs
    are immutable, so callers only request indices for cells being allocated.
    """
    if len(selected_rows) == 0:
        return {}
    order = np.argsort(inverse, kind="stable")
    boundaries = np.r_[0, np.cumsum(counts)]
    result = {}
    for row in selected_rows:
        members = order[boundaries[row]:boundaries[row + 1]]
        points = points_object[members]
        centroid = np.mean(points, axis=0)
        distances = np.sum((points - centroid) ** 2, axis=1)
        result[int(row)] = int(members[int(np.argmin(distances))])
    return result


def _frontmost_rows_by_pixel(
    pixels_uv: np.ndarray, projected_depth_m: np.ndarray
) -> np.ndarray:
    """Keep one nearest stored voxel for each observed camera pixel.

    One RGB-D pixel contains only its first surface.  Updating stored voxels
    behind that surface treats unobservable geometry as fresh evidence and
    needlessly scales with every hidden layer of a large object map.
    """
    pixels = np.asarray(pixels_uv, dtype=np.int64)
    depths = np.asarray(projected_depth_m, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1:] != (2,):
        raise ValueError("pixels_uv must have shape (N, 2)")
    if depths.shape != (len(pixels),):
        raise ValueError("projected_depth_m must align with pixels_uv")
    candidates = np.flatnonzero(
        (pixels[:, 0] >= 0) & (pixels[:, 1] >= 0) & np.isfinite(depths)
    )
    if candidates.size == 0:
        return candidates
    candidate_pixels = pixels[candidates]
    width = int(np.max(candidate_pixels[:, 0])) + 1
    linear_pixels = candidate_pixels[:, 1] * width + candidate_pixels[:, 0]
    order = np.lexsort((depths[candidates], linear_pixels))
    ordered_pixels = linear_pixels[order]
    first_at_pixel = np.r_[True, ordered_pixels[1:] != ordered_pixels[:-1]]
    return candidates[order[first_at_pixel]]


def _largest_connected_component_mask(
    indices: np.ndarray, *, radius_voxels: int
) -> np.ndarray:
    """Select the dominant local surface and reject detached depth outliers."""

    if len(indices) == 0:
        return np.zeros(0, dtype=np.bool_)
    lookup = {tuple(int(value) for value in row): i for i, row in enumerate(indices)}
    remaining = set(lookup)
    components: list[list[tuple[int, int, int]]] = []
    offsets = [
        (dx, dy, dz)
        for dx in range(-radius_voxels, radius_voxels + 1)
        for dy in range(-radius_voxels, radius_voxels + 1)
        for dz in range(-radius_voxels, radius_voxels + 1)
        if (dx, dy, dz) != (0, 0, 0)
    ]
    while remaining:
        seed = remaining.pop()
        component = [seed]
        stack = [seed]
        while stack:
            current = stack.pop()
            for offset in offsets:
                neighbor = tuple(current[axis] + offset[axis] for axis in range(3))
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.append(neighbor)
                    stack.append(neighbor)
        components.append(component)
    largest = max(components, key=len)
    mask = np.zeros(len(indices), dtype=np.bool_)
    mask[[lookup[key] for key in largest]] = True
    return mask


@dataclass(frozen=True)
class ObjectSubmapUpdate:
    """Counts produced by one tracked-object surface integration."""

    observed_voxel_count: int
    allocated_voxel_count: int


@dataclass(frozen=True)
class ObjectSubmapConfig:
    """Continuous local-surface belief without one-frame deletion rules."""

    voxel_size_m: float = 0.01
    new_surface_probability: float = 0.5
    active_surface_probability: float = 0.7
    surface_increment: float = 0.85
    empty_decrement: float = 0.85
    depth_standard_deviation_m: float = 0.015
    minimum_log_odds: float = -10.0
    maximum_log_odds: float = 10.0
    initial_connectivity_radius_voxels: int = 2

    def __post_init__(self) -> None:
        positive = (
            self.voxel_size_m,
            self.surface_increment,
            self.empty_decrement,
            self.depth_standard_deviation_m,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("object-submap scales must be positive and finite")
        probabilities = (
            self.new_surface_probability,
            self.active_surface_probability,
        )
        if any(not 0.0 < value < 1.0 for value in probabilities):
            raise ValueError("object-submap probabilities must lie in (0, 1)")
        if self.minimum_log_odds >= self.maximum_log_odds:
            raise ValueError("object-submap log-odds bounds must be increasing")
        if self.initial_connectivity_radius_voxels < 1:
            raise ValueError("initial connectivity radius must be positive")


@dataclass(frozen=True)
class ObjectSubmapDepthUpdate:
    evaluated_voxel_count: int
    surface_evidence_sum: float
    empty_evidence_sum: float
    occluded_evidence_sum: float
    active_voxel_count: int


@dataclass(frozen=True)
class ObjectSubmapMaskDepthUpdate:
    """Continuous shape correction from one current instance mask and depth image."""

    evaluated_voxel_count: int
    strengthened_voxel_count: int
    weakened_voxel_count: int
    occluded_voxel_count: int
    active_voxel_count: int


@dataclass(frozen=True)
class ObjectSubmapEmpiricalEvidenceUpdate:
    """Evidence from an unassociated old-voxel empirical ISM update.

    Object negative evidence requires fresh negative measurements and low
    posterior voxel occupancy. The caller gates insufficient reference coverage.
    """

    stored_voxel_count: int
    reference_voxel_count: int
    evaluated_voxel_count: int
    updated_voxel_count: int
    strengthened_voxel_count: int
    weakened_voxel_count: int
    g_sum: float
    object_log_odds_evidence: float
    object_evidence_gated: bool
    active_voxel_count: int
    observable_voxel_count: int = 0
    absent_voxel_count: int = 0
    absent_fraction: float = 0.0

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "stored_voxel_count": self.stored_voxel_count,
            "reference_voxel_count": self.reference_voxel_count,
            "evaluated_voxel_count": self.evaluated_voxel_count,
            "updated_voxel_count": self.updated_voxel_count,
            "strengthened_voxel_count": self.strengthened_voxel_count,
            "weakened_voxel_count": self.weakened_voxel_count,
            "g_sum": self.g_sum,
            "object_log_odds_evidence": self.object_log_odds_evidence,
            "object_evidence_gated": self.object_evidence_gated,
            "observable_voxel_count": self.observable_voxel_count,
            "absent_voxel_count": self.absent_voxel_count,
            "absent_fraction": self.absent_fraction,
            "active_voxel_count": self.active_voxel_count,
        }


@dataclass(frozen=True)
class ObjectSubmapSnapshot:
    """Immutable object-local geometry and its current world pose."""

    object_id: str
    label: str
    voxel_size_m: float
    T_world_object: np.ndarray
    voxel_indices_object: np.ndarray
    point_counts: np.ndarray
    observation_counts: np.ndarray
    reference_colors_rgb: np.ndarray
    reference_points_object: np.ndarray
    last_observed_sequences: np.ndarray
    voxel_occupancy_log_odds: np.ndarray
    active_surface_probability: float

    def __post_init__(self) -> None:
        object_id = str(self.object_id).strip()
        label = str(self.label).strip()
        size = float(self.voxel_size_m)
        transform = _rigid_transform(self.T_world_object, "T_world_object")
        indices = _point_rows(
            self.voxel_indices_object, "voxel_indices_object", np.int64
        )
        colors = _point_rows(
            self.reference_colors_rgb, "reference_colors_rgb", np.uint8
        )
        reference_points = _point_rows(
            self.reference_points_object, "reference_points_object", np.float64
        )
        point_counts = np.array(self.point_counts, dtype=np.uint64, copy=True)
        observation_counts = np.array(
            self.observation_counts, dtype=np.uint32, copy=True
        )
        sequences = np.array(
            self.last_observed_sequences, dtype=np.int64, copy=True
        )
        log_odds = np.array(
            self.voxel_occupancy_log_odds, dtype=np.float32, copy=True
        )
        active_probability = float(self.active_surface_probability)
        count = indices.shape[0]
        if not object_id or not label:
            raise ValueError("object_id and label must be non-empty")
        if not np.isfinite(size) or size <= 0.0:
            raise ValueError("voxel_size_m must be positive and finite")
        if any(
            values.shape != (count,)
            for values in (point_counts, observation_counts, sequences, log_odds)
        ):
            raise ValueError("object submap state must align with voxel indices")
        if colors.shape != (count, 3):
            raise ValueError("reference_colors_rgb must align with voxel indices")
        if reference_points.shape != (count, 3) or not np.isfinite(reference_points).all():
            raise ValueError("reference_points_object must be finite and align with voxel indices")
        if not np.array_equal(np.floor(reference_points / size).astype(np.int64), indices):
            raise ValueError("reference points must belong to their voxel cells")
        if np.any(point_counts < 1) or np.any(observation_counts < 1):
            raise ValueError("object submap counts must be positive")
        if not np.isfinite(log_odds).all() or not 0.0 < active_probability < 1.0:
            raise ValueError("object submap surface belief must be valid")
        if count and np.unique(indices, axis=0).shape[0] != count:
            raise ValueError("object-local voxel indices must be unique")
        for values in (
            indices,
            point_counts,
            observation_counts,
            colors,
            reference_points,
            sequences,
            log_odds,
        ):
            values.setflags(write=False)
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "voxel_size_m", size)
        object.__setattr__(self, "T_world_object", transform)
        object.__setattr__(self, "voxel_indices_object", indices)
        object.__setattr__(self, "point_counts", point_counts)
        object.__setattr__(self, "observation_counts", observation_counts)
        object.__setattr__(self, "reference_colors_rgb", colors)
        object.__setattr__(self, "reference_points_object", reference_points)
        object.__setattr__(self, "last_observed_sequences", sequences)
        object.__setattr__(self, "voxel_occupancy_log_odds", log_odds)
        object.__setattr__(self, "active_surface_probability", active_probability)

    @property
    def voxel_count(self) -> int:
        return int(self.voxel_indices_object.shape[0])

    @property
    def surface_probabilities(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.voxel_occupancy_log_odds))

    @property
    def extent_object_m(self) -> np.ndarray:
        """Axis-aligned local dimensions derived from currently active voxels."""

        if self.voxel_count == 0:
            return np.zeros(3, dtype=np.float64)
        lower = np.min(self.voxel_indices_object, axis=0) * self.voxel_size_m
        upper = (np.max(self.voxel_indices_object, axis=0) + 1) * self.voxel_size_m
        return upper - lower

    def points_world(self, T_world_object: np.ndarray | None = None) -> np.ndarray:
        """Project object-local voxel centers using a current object pose."""

        centers_object = (
            self.voxel_indices_object.astype(np.float64) + 0.5
        ) * self.voxel_size_m
        transform = (
            self.T_world_object
            if T_world_object is None
            else _rigid_transform(T_world_object, "T_world_object")
        )
        rotation = transform[:3, :3]
        translation = transform[:3, 3]
        return centers_object @ rotation.T + translation

    def reference_points_world(self, T_world_object: np.ndarray | None = None) -> np.ndarray:
        """Transform the measured surface points paired with reference RGB.

        Keep points_world() as cell centers for boxes and voxel rendering.
        Residual measurements must use this paired surface geometry instead.
        """
        transform = (self.T_world_object if T_world_object is None
                     else _rigid_transform(T_world_object, "T_world_object"))
        return self.reference_points_object @ transform[:3, :3].T + transform[:3, 3]


@dataclass
class _ObjectVoxelState:
    point_count: int
    observation_count: int
    reference_color_rgb: np.ndarray
    reference_point_object: np.ndarray
    last_observed_sequence: int
    voxel_occupancy_log_odds: float


class ObjectSubmap:
    """Incrementally correct one rigid object's geometry in local coordinates."""

    def __init__(
        self,
        object_id: str,
        label: str,
        *,
        voxel_size_m: float = 0.01,
        config: ObjectSubmapConfig | None = None,
    ):
        object_id = str(object_id).strip()
        label = str(label).strip()
        voxel_size_m = float(voxel_size_m)
        if not object_id or not label:
            raise ValueError("object_id and label must be non-empty")
        if not np.isfinite(voxel_size_m) or voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be positive and finite")
        self.object_id = object_id
        self.label = label
        self.config = (
            ObjectSubmapConfig(voxel_size_m=voxel_size_m)
            if config is None
            else config
        )
        if not np.isclose(self.config.voxel_size_m, voxel_size_m):
            raise ValueError("object-submap config and voxel size must match")
        self.voxel_size_m = voxel_size_m
        self._T_world_object = _rigid_transform(np.eye(4), "T_world_object")
        self._voxels: dict[tuple[int, int, int], _ObjectVoxelState] = {}
        self._last_sequence_id = -1

    @property
    def allocated_voxel_count(self) -> int:
        return len(self._voxels)

    @property
    def active_voxel_count(self) -> int:
        threshold = probability_to_log_odds(
            self.config.active_surface_probability
        )
        return sum(
            state.voxel_occupancy_log_odds >= threshold
            for state in self._voxels.values()
        )

    def integrate_surface(
        self,
        points_world: np.ndarray,
        colors_rgb: np.ndarray,
        T_world_object: np.ndarray,
        *,
        sequence_id: int,
        observation_weight: float = 1.0,
        reinforce_existing: bool = True,
    ) -> ObjectSubmapUpdate:
        """Transform a tracked surface into object coordinates and merge it."""

        points = _point_rows(points_world, "points_world", np.float64)
        colors = _point_rows(colors_rgb, "colors_rgb", np.uint8)
        transform = _rigid_transform(T_world_object, "T_world_object")
        sequence_id = int(sequence_id)
        if points.shape[0] < 1:
            raise ValueError("object surface must contain at least one point")
        if colors.shape != points.shape:
            raise ValueError("colors_rgb must align with points_world")
        if not np.isfinite(points).all():
            raise ValueError("points_world must be finite")
        if sequence_id < 0:
            raise ValueError("sequence_id must be non-negative")
        if sequence_id < self._last_sequence_id:
            raise ValueError("object observations must not move backward in time")
        observation_weight = float(observation_weight)
        if not np.isfinite(observation_weight) or not 0.0 <= observation_weight <= 1.0:
            raise ValueError("observation_weight must lie in [0, 1]")
        if not isinstance(reinforce_existing, bool):
            raise ValueError("reinforce_existing must be boolean")

        rotation = transform[:3, :3]
        translation = transform[:3, 3]
        points_object = (points - translation) @ rotation
        initial_integration = not self._voxels
        indices = np.floor(points_object / self.voxel_size_m).astype(np.int64)
        unique, inverse, counts = np.unique(
            indices, axis=0, return_inverse=True, return_counts=True
        )
        if initial_integration:
            connected = _largest_connected_component_mask(
                unique,
                radius_voxels=self.config.initial_connectivity_radius_voxels,
            )
            rows = np.flatnonzero(connected)
        else:
            rows = np.arange(len(unique))
        keys = [tuple(int(value) for value in index) for index in unique[rows]]
        new_rows = np.asarray([
            row for row, key in zip(rows, keys) if key not in self._voxels
        ], dtype=np.int64)
        reference_indices = _group_reference_indices(
            points_object, inverse, counts, new_rows,
        )
        initial_log_odds = float(
            probability_to_log_odds(self.config.new_surface_probability)
            * observation_weight
        )

        allocated = 0
        for row, key in zip(rows, keys):
            point_count = counts[row]
            state = self._voxels.get(key)
            if state is None:
                self._voxels[key] = _ObjectVoxelState(
                    point_count=int(point_count),
                    observation_count=1,
                    reference_color_rgb=colors[reference_indices[row]].copy(),
                    reference_point_object=points_object[reference_indices[row]].copy(),
                    last_observed_sequence=sequence_id,
                    voxel_occupancy_log_odds=initial_log_odds,
                )
                allocated += 1
            else:
                state.point_count += int(point_count)
                state.observation_count += 1
                state.last_observed_sequence = sequence_id
                if reinforce_existing:
                    state.voxel_occupancy_log_odds = min(
                        self.config.maximum_log_odds,
                        state.voxel_occupancy_log_odds
                        + self.config.surface_increment * observation_weight,
                    )
        self._T_world_object = transform
        self._last_sequence_id = sequence_id
        return ObjectSubmapUpdate(
            observed_voxel_count=int(len(rows)),
            allocated_voxel_count=allocated,
        )

    def update_from_masked_depth(
        self,
        frame: RGBDFrame,
        instance_mask: np.ndarray,
        T_world_object: np.ndarray,
        *,
        sequence_id: int,
        observation_weight: float = 1.0,
        depth_standard_deviation_m: float | None = None,
        pixel_responsibility: np.ndarray | None = None,
    ) -> ObjectSubmapMaskDepthUpdate:
        """Correct stored shape using the current object's mask and depth.

        A saved voxel receives positive shape evidence only when it projects
        inside the current instance mask at a matching depth.  A voxel outside
        that mask is weakened only if its ray is not foreground-occluded.  This
        removes early mask spill (for example, shelf pixels inside a pot mask)
        without treating a robot arm or person as object disappearance.
        """

        transform = _rigid_transform(T_world_object, "T_world_object")
        mask = np.asarray(instance_mask, dtype=np.bool_)
        if mask.shape != frame.depth_m.shape:
            raise ValueError("instance mask must match frame depth")
        if pixel_responsibility is None:
            # A non-overlapping observation fully supports its own mask.
            responsibility = np.ones(mask.shape, dtype=np.float32)
        else:
            responsibility = np.asarray(pixel_responsibility, dtype=np.float32)
            if responsibility.shape != mask.shape:
                raise ValueError("pixel_responsibility must match instance mask")
            if not np.isfinite(responsibility).all() or np.any(
                (responsibility < 0.0) | (responsibility > 1.0)
            ):
                raise ValueError("pixel_responsibility must lie in [0, 1]")
        sequence_id = int(sequence_id)
        weight = float(observation_weight)
        if sequence_id < self._last_sequence_id:
            raise ValueError("object observations must not move backward in time")
        if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError("observation_weight must lie in [0, 1]")
        sigma = (
            self.config.depth_standard_deviation_m
            if depth_standard_deviation_m is None
            else float(depth_standard_deviation_m)
        )
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("depth uncertainty must be positive and finite")
        keys = sorted(self._voxels)
        if not keys:
            return ObjectSubmapMaskDepthUpdate(0, 0, 0, 0, 0)
        indices = np.asarray(keys, dtype=np.int64)
        centers_object = (indices.astype(np.float64) + 0.5) * self.voxel_size_m
        points_world = centers_object @ transform[:3, :3].T + transform[:3, 3]
        residual = project_old_map_to_depth(
            points_world, frame.depth_m, frame.intrinsics, frame.pose
        )
        probabilities = depth_observation_probabilities(residual.residual_m, sigma)
        valid_rows = np.flatnonzero(probabilities.valid)
        valid_rows = valid_rows[_frontmost_rows_by_pixel(
            residual.pixels_uv[valid_rows],
            residual.projected_depth_m[valid_rows],
        )]
        if valid_rows.size == 0:
            self._T_world_object = transform
            self._last_sequence_id = sequence_id
            return ObjectSubmapMaskDepthUpdate(0, 0, 0, 0, self.active_voxel_count)
        pixels = residual.pixels_uv[valid_rows]
        inside_mask = mask[pixels[:, 1], pixels[:, 0]]
        pixel_support = responsibility[pixels[:, 1], pixels[:, 0]]
        mask_pixel_count = int(np.count_nonzero(mask))
        observation_coverage = (
            1.0
            if pixel_responsibility is None
            else float(np.sum(responsibility[mask]) / mask_pixel_count)
            if mask_pixel_count else 0.0
        )
        surface = probabilities.surface[valid_rows]
        unoccluded = surface + probabilities.empty[valid_rows]
        occluded = probabilities.occluded[valid_rows]
        positive = weight * surface * inside_mask * pixel_support
        # A largely shared/uncertain mask cannot disprove all stored geometry.
        # Its coverage continuously scales negative evidence to zero.
        negative = weight * observation_coverage * unoccluded * ~inside_mask
        strengthened = 0
        weakened = 0
        for local_row, row in enumerate(valid_rows):
            delta = (
                self.config.surface_increment * positive[local_row]
                - self.config.empty_decrement * negative[local_row]
            )
            if delta > 0.0:
                strengthened += 1
            elif delta < 0.0:
                weakened += 1
            if delta == 0.0:
                continue
            state = self._voxels[keys[int(row)]]
            state.voxel_occupancy_log_odds = float(np.clip(
                state.voxel_occupancy_log_odds + delta,
                self.config.minimum_log_odds,
                self.config.maximum_log_odds,
            ))
            if delta > 0.0:
                state.last_observed_sequence = sequence_id
        self._T_world_object = transform
        self._last_sequence_id = sequence_id
        return ObjectSubmapMaskDepthUpdate(
            evaluated_voxel_count=int(valid_rows.size),
            strengthened_voxel_count=strengthened,
            weakened_voxel_count=weakened,
            occluded_voxel_count=int(np.count_nonzero(occluded > unoccluded)),
            active_voxel_count=self.active_voxel_count,
        )

    def update_from_depth(
        self,
        frame: RGBDFrame,
        T_world_object: np.ndarray,
        *,
        sequence_id: int,
        observation_weight: float = 1.0,
        depth_standard_deviation_m: float | None = None,
        include_surface_evidence: bool = True,
    ) -> ObjectSubmapDepthUpdate:
        """Accumulate surface/empty evidence; occlusion contributes zero."""

        transform = _rigid_transform(T_world_object, "T_world_object")
        sequence_id = int(sequence_id)
        weight = float(observation_weight)
        if sequence_id < self._last_sequence_id:
            raise ValueError("object observations must not move backward in time")
        if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError("observation_weight must lie in [0, 1]")
        sigma = (
            self.config.depth_standard_deviation_m
            if depth_standard_deviation_m is None
            else float(depth_standard_deviation_m)
        )
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("depth uncertainty must be positive and finite")
        keys = sorted(self._voxels)
        if not keys:
            return ObjectSubmapDepthUpdate(0, 0.0, 0.0, 0.0, 0)
        indices = np.asarray(keys, dtype=np.int64)
        centers_object = (indices.astype(np.float64) + 0.5) * self.voxel_size_m
        points_world = centers_object @ transform[:3, :3].T + transform[:3, 3]
        residual = project_old_map_to_depth(
            points_world,
            frame.depth_m,
            frame.intrinsics,
            frame.pose,
        )
        probabilities = depth_observation_probabilities(residual.residual_m, sigma)
        deltas = -weight * probabilities.empty * self.config.empty_decrement
        if include_surface_evidence:
            deltas += (
                weight * probabilities.surface * self.config.surface_increment
            )
        for row in np.flatnonzero(probabilities.valid):
            state = self._voxels[keys[int(row)]]
            state.voxel_occupancy_log_odds = float(
                np.clip(
                    state.voxel_occupancy_log_odds + deltas[row],
                    self.config.minimum_log_odds,
                    self.config.maximum_log_odds,
                )
            )
            if probabilities.surface[row] >= probabilities.empty[row]:
                state.last_observed_sequence = sequence_id
        self._T_world_object = transform
        self._last_sequence_id = sequence_id
        return ObjectSubmapDepthUpdate(
            evaluated_voxel_count=int(np.count_nonzero(probabilities.valid)),
            surface_evidence_sum=float(np.sum(probabilities.surface) * weight),
            empty_evidence_sum=float(np.sum(probabilities.empty) * weight),
            occluded_evidence_sum=float(np.sum(probabilities.occluded) * weight),
            active_voxel_count=self.active_voxel_count,
        )

    def apply_unassociated_voxel_evidence(
        self,
        voxel_indices_object: np.ndarray,
        g_log_odds: np.ndarray,
        *,
        stored_voxel_count: int,
        reference_voxel_count: int | None = None,
        apply_object_evidence: bool = True,
        absent_voxel_probability: float = 0.5,
        minimum_absent_fraction: float = 0.5,
        object_negative_evidence_scale: float = 1.0,
        evidence_eligible_mask: np.ndarray | None = None,
    ) -> ObjectSubmapEmpiricalEvidenceUpdate:
        """Apply fitted ``g(Z)`` only to evaluated old surface voxels.

        The caller has already classified every voxel with the raw depth
        residual. Thus occluded, invalid, head-excluded and out-of-view
        voxels arrive with zero evidence and are deliberately left unchanged.
        ``reference_voxel_count`` freezes both the coverage reference and
        the object absence denominator at the start of an unassociated
        episode, including occluded and subsequently inactive voxels.
        ``apply_object_evidence`` can
        retain valid voxel updates while keeping the object aggregate neutral
        under low coverage.
        """

        indices = _point_rows(
            voxel_indices_object, "voxel_indices_object", np.int64
        )
        evidence = np.asarray(g_log_odds, dtype=np.float64)
        if not 0 < absent_voxel_probability < 1 or not 0 < minimum_absent_fraction <= 1:
            raise ValueError("absence thresholds must be probabilities")
        if not np.isfinite(object_negative_evidence_scale) or object_negative_evidence_scale <= 0:
            raise ValueError("object evidence scale must be positive and finite")
        absent_threshold = probability_to_log_odds(absent_voxel_probability)
        if evidence.shape != (len(indices),) or not np.isfinite(evidence).all():
            raise ValueError("g_log_odds must be finite and align with voxel indices")
        eligible = evidence != 0 if evidence_eligible_mask is None else np.asarray(evidence_eligible_mask, dtype=bool)
        if eligible.shape != evidence.shape:
            raise ValueError("evidence eligibility must align with voxel indices")
        saved_count = int(stored_voxel_count)
        if saved_count < 0:
            raise ValueError("stored_voxel_count must be non-negative")
        reference_count = (
            saved_count if reference_voxel_count is None
            else int(reference_voxel_count)
        )
        if reference_count < saved_count:
            raise ValueError(
                "reference_voxel_count cannot be smaller than current stored count"
            )
        if saved_count == 0:
            if len(indices):
                raise ValueError("zero stored voxels cannot have evaluated indices")
            # The previous negative evidence has already deactivated every
            # local surface voxel. There is no fresh observation to turn
            # into object evidence this frame, even if a reference remains.
            return ObjectSubmapEmpiricalEvidenceUpdate(
                stored_voxel_count=0,
                reference_voxel_count=reference_count,
                evaluated_voxel_count=0,
                updated_voxel_count=0,
                strengthened_voxel_count=0,
                weakened_voxel_count=0,
                g_sum=0.0,
                object_log_odds_evidence=0.0,
                object_evidence_gated=not apply_object_evidence,
                active_voxel_count=self.active_voxel_count,
            )

        updated = strengthened = weakened = 0
        g_sum = 0.0
        absent = 0
        observable = 0
        for index, delta, can_observe in zip(indices, evidence, eligible):
            if not can_observe:
                continue
            state = self._voxels.get(tuple(index))
            if state is None:
                # A stale snapshot must not create geometry or affect the
                # object-level aggregate.
                continue
            observable += 1
            if delta == 0.0:
                continue
            state.voxel_occupancy_log_odds = float(np.clip(
                state.voxel_occupancy_log_odds + delta,
                self.config.minimum_log_odds,
                self.config.maximum_log_odds,
            ))
            updated += 1
            absent += int(state.voxel_occupancy_log_odds < absent_threshold and delta < 0)
            strengthened += int(delta > 0.0)
            weakened += int(delta < 0.0)
            g_sum += float(delta)
        # Only fresh, nonzero likelihood measurements vote. A previously low
        # voxel behind an occluder (delta == 0) cannot repeatedly delete an object.
        # Unknown/occluded voxels do not vote for absence, but remain in the
        # frozen whole-object denominator. A small observable subset must
        # not be interpreted as complete object absence.
        decision = voxel_votes_to_object_evidence(
            absent_voxel_count=absent, reference_voxel_count=reference_count,
            updated_voxel_count=updated, apply_object_evidence=apply_object_evidence,
            minimum_absent_fraction=minimum_absent_fraction,
            negative_evidence_scale=object_negative_evidence_scale,
        )
        absent_fraction = decision.absent_fraction
        object_delta = decision.log_odds_evidence
        return ObjectSubmapEmpiricalEvidenceUpdate(
            stored_voxel_count=saved_count,
            reference_voxel_count=reference_count,
            evaluated_voxel_count=len(indices),
            updated_voxel_count=updated,
            strengthened_voxel_count=strengthened,
            weakened_voxel_count=weakened,
            g_sum=g_sum,
            object_log_odds_evidence=(
                object_delta
            ),
            object_evidence_gated=not apply_object_evidence,
            active_voxel_count=self.active_voxel_count,
            observable_voxel_count=observable,
            absent_voxel_count=absent,
            absent_fraction=absent_fraction,
        )

    def snapshot(self) -> ObjectSubmapSnapshot:
        threshold = probability_to_log_odds(
            self.config.active_surface_probability
        )
        keys = sorted(
            key
            for key, state in self._voxels.items()
            if state.voxel_occupancy_log_odds >= threshold
        )
        indices = np.asarray(keys, dtype=np.int64).reshape((-1, 3))
        point_counts = np.asarray(
            [self._voxels[key].point_count for key in keys], dtype=np.uint64
        )
        observation_counts = np.asarray(
            [self._voxels[key].observation_count for key in keys], dtype=np.uint32
        )
        sequences = np.asarray(
            [self._voxels[key].last_observed_sequence for key in keys],
            dtype=np.int64,
        )
        log_odds = np.asarray(
            [self._voxels[key].voxel_occupancy_log_odds for key in keys],
            dtype=np.float32,
        )
        colors = np.empty((len(keys), 3), dtype=np.uint8)
        reference_points = np.empty((len(keys), 3), dtype=np.float64)
        for row, key in enumerate(keys):
            colors[row] = self._voxels[key].reference_color_rgb
            reference_points[row] = self._voxels[key].reference_point_object
        return ObjectSubmapSnapshot(
            object_id=self.object_id,
            label=self.label,
            voxel_size_m=self.voxel_size_m,
            T_world_object=self._T_world_object,
            voxel_indices_object=indices,
            point_counts=point_counts,
            observation_counts=observation_counts,
            reference_colors_rgb=colors,
            reference_points_object=reference_points,
            last_observed_sequences=sequences,
            voxel_occupancy_log_odds=log_odds,
            active_surface_probability=self.config.active_surface_probability,
        )


class MovableObjectMap:
    """Own independently movable submaps indexed by persistent object ID."""

    def __init__(self, *, voxel_size_m: float = 0.01) -> None:
        voxel_size_m = float(voxel_size_m)
        if not np.isfinite(voxel_size_m) or voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be positive and finite")
        self.voxel_size_m = voxel_size_m
        self._submaps: dict[str, ObjectSubmap] = {}

    def __len__(self) -> int:
        return len(self._submaps)

    def __contains__(self, object_id: object) -> bool:
        return str(object_id) in self._submaps

    def get(self, object_id: str) -> ObjectSubmap:
        return self._submaps[str(object_id)]

    def integrate_surface(
        self,
        *,
        object_id: str,
        label: str,
        points_world: np.ndarray,
        colors_rgb: np.ndarray,
        T_world_object: np.ndarray,
        sequence_id: int,
    ) -> ObjectSubmapUpdate:
        key = str(object_id).strip()
        submap = self._submaps.get(key)
        if submap is None:
            submap = ObjectSubmap(key, label, voxel_size_m=self.voxel_size_m)
            self._submaps[key] = submap
        elif submap.label != str(label).strip():
            raise ValueError("one persistent object ID cannot change labels here")
        return submap.integrate_surface(
            points_world,
            colors_rgb,
            T_world_object,
            sequence_id=sequence_id,
        )
