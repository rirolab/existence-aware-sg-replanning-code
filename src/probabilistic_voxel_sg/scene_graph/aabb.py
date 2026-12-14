"""World-axis-aligned boxes for object-local voxel submaps.

The persistent submap stores integer voxel cells in an object coordinate
system.  A scene graph, however, needs a conservative world-space box for
each current object pose.  This module is intentionally geometry-only: it
does not decide object existence, lifecycle, or spatial relations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probabilistic_voxel_sg.mapping.submap import ObjectSubmapSnapshot


def _rigid_transform(value: np.ndarray, name: str) -> np.ndarray:
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=1e-8):
        raise ValueError(f"{name} must use homogeneous rigid-transform form")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError(f"{name} rotation must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError(f"{name} rotation must have determinant one")
    return transform.copy()


@dataclass(frozen=True)
class WorldAABB:
    """A conservative axis-aligned world box for one persistent object."""

    object_id: str
    label: str
    min_xyz: np.ndarray
    max_xyz: np.ndarray
    source_voxel_count: int

    def __post_init__(self) -> None:
        object_id = str(self.object_id).strip()
        label = str(self.label).strip()
        minimum = np.asarray(self.min_xyz, dtype=np.float64).copy()
        maximum = np.asarray(self.max_xyz, dtype=np.float64).copy()
        count = int(self.source_voxel_count)
        if not object_id or not label:
            raise ValueError("object_id and label must be non-empty")
        if minimum.shape != (3,) or maximum.shape != (3,):
            raise ValueError("AABB bounds must be 3-vectors")
        if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
            raise ValueError("AABB bounds must be finite")
        if np.any(maximum <= minimum):
            raise ValueError("AABB maximum must exceed minimum on every axis")
        if count < 1:
            raise ValueError("source_voxel_count must be positive")
        minimum.setflags(write=False)
        maximum.setflags(write=False)
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "min_xyz", minimum)
        object.__setattr__(self, "max_xyz", maximum)
        object.__setattr__(self, "source_voxel_count", count)

    @property
    def center_xyz(self) -> np.ndarray:
        return (self.min_xyz + self.max_xyz) / 2.0

    @property
    def extent_xyz(self) -> np.ndarray:
        return self.max_xyz - self.min_xyz

    @property
    def corners_world(self) -> np.ndarray:
        return np.asarray([[self.max_xyz[d] if i & (1 << d) else self.min_xyz[d]
                            for d in range(3)] for i in range(8)])

    @property
    def volume(self) -> float:
        return float(np.prod(self.extent_xyz))


def object_submap_world_aabb(
    snapshot: ObjectSubmapSnapshot,
    T_world_object: np.ndarray | None = None,
) -> WorldAABB | None:
    """Return the world AABB enclosing all active object-local voxel cells.

    The input snapshot contains only active voxels.  Each index denotes a
    full cube ``[index * voxel_size, (index + 1) * voxel_size]`` rather than a
    point at its centre.  We transform all eight corners of their joint local
    bounding box, then take world-axis minima/maxima.  This remains correct
    when object-pose rotation is added to the live runtime.

    ``None`` represents a registered object with no active geometry and lets
    the lifecycle layer keep it uncertain without inventing a zero-size box.
    """

    if not isinstance(snapshot, ObjectSubmapSnapshot):
        raise TypeError("snapshot must be an ObjectSubmapSnapshot")
    if snapshot.voxel_count == 0:
        return None

    transform = _rigid_transform(
        snapshot.T_world_object if T_world_object is None else T_world_object,
        "T_world_object",
    )
    indices = snapshot.voxel_indices_object.astype(np.float64)
    local_minimum = np.min(indices, axis=0) * snapshot.voxel_size_m
    local_maximum = (np.max(indices, axis=0) + 1.0) * snapshot.voxel_size_m
    corners = np.asarray(
        [
            (x, y, z)
            for x in (local_minimum[0], local_maximum[0])
            for y in (local_minimum[1], local_maximum[1])
            for z in (local_minimum[2], local_maximum[2])
        ],
        dtype=np.float64,
    )
    world_corners = corners @ transform[:3, :3].T + transform[:3, 3]
    return WorldAABB(
        object_id=snapshot.object_id,
        label=snapshot.label,
        min_xyz=np.min(world_corners, axis=0),
        max_xyz=np.max(world_corners, axis=0),
        source_voxel_count=snapshot.voxel_count,
    )


def world_voxel_points_aabb(
    object_id: str,
    label: str,
    points_world_m: np.ndarray,
    voxel_size_m: float,
    *,
    xy_margin_m: float = 0.0,
    coordinate_percentiles: tuple[float, float] = (0.0, 100.0),
) -> WorldAABB | None:
    """Return the world AABB enclosing a fixed structure's occupied voxels.

    Workspace structures are already stored in world coordinates rather than
    in an object-local submap.  Their displayed samples are assigned to the
    same world voxel grid used by the structural point cloud, so the returned
    bounds enclose whole cells and do not collapse for planar surfaces.
    """

    points = np.asarray(points_world_m, dtype=np.float64)
    voxel_size = float(voxel_size_m)
    xy_margin = float(xy_margin_m)
    lower_percentile, upper_percentile = (
        float(value) for value in coordinate_percentiles
    )
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world_m must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points_world_m must be finite")
    if not np.isfinite(voxel_size) or voxel_size <= 0.0:
        raise ValueError("voxel_size_m must be finite and positive")
    if not np.isfinite(xy_margin) or xy_margin < 0.0:
        raise ValueError("xy_margin_m must be finite and non-negative")
    if not 0.0 <= lower_percentile < upper_percentile <= 100.0:
        raise ValueError("coordinate_percentiles must be increasing within [0, 100]")
    if len(points) == 0:
        return None

    indices = np.floor(points / voxel_size).astype(np.int64)
    unique_indices = np.unique(indices, axis=0)
    lower, upper = np.percentile(
        points, (lower_percentile, upper_percentile), axis=0
    )
    minimum = np.floor(lower / voxel_size) * voxel_size
    maximum = (np.floor(upper / voxel_size) + 1.0) * voxel_size
    minimum[:2] -= xy_margin
    maximum[:2] += xy_margin
    return WorldAABB(
        object_id=object_id,
        label=label,
        min_xyz=minimum,
        max_xyz=maximum,
        source_voxel_count=len(unique_indices),
    )
