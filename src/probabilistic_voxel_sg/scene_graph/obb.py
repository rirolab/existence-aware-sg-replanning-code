"""Oriented boxes and exact convex overlaps shared by rendering and relations."""

from dataclasses import dataclass
import itertools

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .aabb import WorldAABB


@dataclass(frozen=True)
class WorldOBB(WorldAABB):
    """min/max are a compatibility envelope; corners/volume retain orientation."""

    axes_world: np.ndarray
    half_extents_m: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        axes = np.array(self.axes_world, dtype=float, copy=True)
        half = np.array(self.half_extents_m, dtype=float, copy=True)
        if (axes.shape != (3, 3) or half.shape != (3,) or not np.isfinite(axes).all()
                or not np.isfinite(half).all() or np.any(half <= 0)
                or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(axes), 1, atol=1e-6)):
            raise ValueError("OBB axes must be a rotation and half extents must be positive")
        envelope = np.abs(axes) @ half
        if not np.allclose(self.extent_xyz, 2 * envelope, atol=1e-7):
            raise ValueError("OBB envelope does not match its oriented extents")
        axes.setflags(write=False); half.setflags(write=False)
        object.__setattr__(self, "axes_world", axes)
        object.__setattr__(self, "half_extents_m", half)

    @classmethod
    def from_pose(cls, object_id, label, center, axes, half, count):
        center, axes, half = np.asarray(center), np.asarray(axes), np.asarray(half)
        radius = np.abs(axes) @ half
        return cls(object_id, label, center - radius, center + radius, count, axes, half)

    @property
    def corners_world(self):
        signs = np.asarray([[1 if i & (1 << d) else -1 for d in range(3)] for i in range(8)])
        return self.center_xyz + (signs * self.half_extents_m) @ self.axes_world.T

    @property
    def volume(self):
        return float(8 * np.prod(self.half_extents_m))

    def to_dict(self):
        return {"center_xyz": self.center_xyz.tolist(), "axes_world": self.axes_world.tolist(),
                "half_extents_m": self.half_extents_m.tolist(),
                "corners_world": self.corners_world.tolist(), "source_voxel_count": self.source_voxel_count}


def footprint(box):
    points = np.unique(box.corners_world[:, :2], axis=0)
    return points[ConvexHull(points).vertices]


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    points = np.asarray(points)
    return abs(float(np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                            - points[:, 1] * np.roll(points[:, 0], -1)))) / 2


def footprint_intersection_area(a, b):
    output = footprint(a)
    clip = footprint(b)
    for start, end in zip(clip, np.roll(clip, -1, axis=0)):
        if len(output) == 0:
            return 0.0
        edge = end - start
        def side(p):
            delta = p - start
            return edge[0] * delta[1] - edge[1] * delta[0]
        source, output = output, []
        prev = source[-1]; dp = side(prev)
        for current in source:
            dc = side(current)
            if (dp >= -1e-12) != (dc >= -1e-12):
                output.append(prev + dp / (dp - dc) * (current - prev))
            if dc >= -1e-12:
                output.append(current)
            prev, dp = current, dc
        output = np.asarray(output)
    return polygon_area(output)


def _planes(box):
    axes = box.axes_world if isinstance(box, WorldOBB) else np.eye(3)
    half = box.half_extents_m if isinstance(box, WorldOBB) else box.extent_xyz / 2
    normals = np.r_[axes.T, -axes.T]
    return normals, normals @ box.center_xyz + np.r_[half, half]


def contains_point(box, point, tolerance=1e-9):
    normals, offsets = _planes(box)
    return bool(np.all(normals @ np.asarray(point, dtype=float) <= offsets + tolerance))


def intersection_volume(a, b):
    if np.any(np.minimum(a.max_xyz, b.max_xyz) <= np.maximum(a.min_xyz, b.min_xyz)):
        return 0.0
    na, da = _planes(a); nb, db = _planes(b)
    normals, distances = np.r_[na, nb], np.r_[da, db]
    vertices = []
    for box, other_normals, other_distances in ((a, nb, db), (b, na, da)):
        corners = box.corners_world
        for point in corners:
            if np.all(normals @ point <= distances + 1e-9):
                vertices.append(point)
        for i in range(8):
            for bit in (1, 2, 4):
                j = i ^ bit
                if j < i:
                    continue
                start, delta = corners[i], corners[j] - corners[i]
                for normal, distance in zip(other_normals, other_distances):
                    denominator = float(normal @ delta)
                    if abs(denominator) < 1e-12:
                        continue
                    t = float((distance - normal @ start) / denominator)
                    if -1e-9 <= t <= 1 + 1e-9:
                        point = start + np.clip(t, 0, 1) * delta
                        if np.all(normals @ point <= distances + 1e-9):
                            vertices.append(point)
    if len(vertices) < 4:
        return 0.0
    points = np.unique(np.round(vertices, 10), axis=0)
    try:
        return min(float(ConvexHull(points).volume), a.volume, b.volume)
    except QhullError:
        return 0.0


def align_axes(axes, reference):
    """Equivalent signed/permuted PCA frames must not cause 90/180-degree flips."""
    candidates = []
    for permutation in itertools.permutations(range(3)):
        ordered = axes[:, permutation]
        for signs in itertools.product((-1, 1), repeat=3):
            candidate = ordered * signs
            if np.linalg.det(candidate) > 0:
                candidates.append(candidate)
    return max(candidates, key=lambda candidate: float(np.trace(reference.T @ candidate)))
