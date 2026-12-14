"""Observation-driven boxes, independent of persistent existence/shape beliefs."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import label as connected_components

from .aabb import WorldAABB


@dataclass(frozen=True)
class ObjectBoxConfig:
    padding_m: float = 0.005
    update_rate: float = 0.5
    minimum_observation_points: int = 12
    minimum_reliability: float = 0.5
    maximum_occlusion: float = 0.35
    shrink_confirmations: int = 2

    def __post_init__(self):
        if not np.isfinite(self.padding_m) or self.padding_m <= 0:
            raise ValueError('padding_m must be positive')
        if not 0 < self.update_rate <= 1:
            raise ValueError('update_rate must be in (0,1]')
        if not 0 <= self.minimum_reliability <= 1 or not 0 <= self.maximum_occlusion <= 1:
            raise ValueError('reliability/occlusion must be in [0,1]')
        if self.minimum_observation_points < 3 or self.shrink_confirmations < 1:
            raise ValueError('invalid point/confirmation count')


def load_object_box_config(path):
    import yaml
    payload = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    return ObjectBoxConfig(**payload.get('object_boxes', {}))


def clean_box_points(points, voxel_size):
    """Remove detached speckles and robust PCA-axis outliers; never edit the map."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 4:
        return points
    # Bound grid memory for erroneous depth while keeping 26-neighbour topology.
    indices = np.floor(points / voxel_size).astype(np.int64)
    cells, inverse, counts = np.unique(indices, axis=0, return_inverse=True, return_counts=True)
    dimensions = np.ptp(cells, axis=0) + 1
    if np.prod(dimensions.astype(float)) <= 2_000_000:
        grid = np.zeros(tuple(dimensions), dtype=bool)
        shifted = cells - cells.min(axis=0)
        grid[tuple(shifted.T)] = True
        labels, _ = connected_components(grid, structure=np.ones((3, 3, 3)))
        groups = labels[tuple(shifted.T)]
        weights = np.bincount(groups, weights=counts)
        largest = weights.max()
        if largest >= .6 * len(points):
            # Keep substantial secondary surfaces, remove only tiny islands.
            keep = weights[groups] >= max(3, .05 * len(points))
            points = points[keep[inverse]]
    if len(points) >= 12:
        center = np.median(points, axis=0)
        _, axes = np.linalg.eigh(np.cov((points-center).T))
        local = (points-center) @ axes
        median = np.median(local, axis=0)
        spread = 1.4826 * np.median(np.abs(local-median), axis=0)
        keep = np.all(np.abs(local-median) <= np.maximum(3.5*spread, 2*voxel_size), axis=1)
        if keep.sum() >= max(3, .6*len(points)):
            points = points[keep]
    return points


def fit_box(object_id, label, points, padding):
    """Fit a world-axis-aligned box without voxel-grid boundary inflation."""
    points = np.asarray(points)
    if len(points) < 3:
        return None
    return WorldAABB(object_id, label, points.min(axis=0)-padding,
                     points.max(axis=0)+padding, len(points))


@dataclass
class ObjectBoxTracker:
    """World-axis boxes: update size when visible, preserve size when occluded."""
    box: WorldAABB | None = None
    center_object: np.ndarray | None = field(default=None, repr=False)
    reliable_frames: int = 0
    diagnostic: dict = field(default_factory=dict)

    def update(self, object_id, label, pose, active_points, observation_points,
               voxel_size, *, reliable, config=ObjectBoxConfig(), active_points_cleaned=False):
        # Lifecycle/bootstrap decides whether geometry exists. Never resurrect it.
        if len(active_points) == 0:
            self.box = None
            self.center_object = None
            self.reliable_frames = 0
            self.diagnostic = {'reason': 'no_active_geometry'}
            return None
        rotation, translation = pose[:3, :3], pose[:3, 3]
        source = observation_points if reliable and observation_points is not None else active_points
        reason = 'observation' if reliable and observation_points is not None else 'active_initialization'
        can_update = self.box is None or reason == 'observation'
        predicted_center = (None if self.center_object is None
                            else rotation @ self.center_object+translation)
        if can_update:
            # The common stage already cleaned active geometry for every Type.
            cleaned = (np.asarray(source) if active_points_cleaned and reason == 'active_initialization'
                       else clean_box_points(source, voxel_size))
            required = config.minimum_observation_points if reason == 'observation' else 3
            if len(cleaned) >= required:
                measured = fit_box(object_id, label, cleaned, config.padding_m)
                self.reliable_frames = self.reliable_frames+1 if reason == 'observation' else 0
                center, half = measured.center_xyz, measured.extent_xyz/2
                if self.box is not None:
                    previous_half = self.box.extent_xyz/2
                    if self.reliable_frames < config.shrink_confirmations:
                        half = np.maximum(half, previous_half)
                    rate = config.update_rate
                    half = (1-rate)*previous_half+rate*half
                    center = (1-rate)*predicted_center+rate*center
                self.box = WorldAABB(object_id, label, center-half, center+half, len(cleaned))
                # Only the centre follows the object pose. Box edges always
                # remain parallel to the WORLD axes, including after rotations.
                self.center_object = rotation.T @ (center-translation)
                predicted_center = center
                self.diagnostic = {'reason': reason, 'input_points': len(source),
                                   'retained_points': len(cleaned)}
            else:
                self.reliable_frames = 0
                self.diagnostic = {'reason': 'insufficient_points', 'retained_points': len(cleaned)}
        else:
            self.reliable_frames = 0
            self.diagnostic = {'reason': 'occluded_or_missing_hold'}
        if self.box is None:
            return None
        half = self.box.extent_xyz/2
        self.box = WorldAABB(object_id, label, predicted_center-half, predicted_center+half,
                             self.box.source_voxel_count)
        return self.box
