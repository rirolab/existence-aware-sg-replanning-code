"""Sparse world-aligned voxel representation and mapping utilities."""

from .coordinates import (
    voxel_indices_to_world_centers,
    world_points_to_voxel_indices,
)
from .active_geometry import (
    ActiveGeometryBlock,
    ActiveGeometrySnapshot,
    BlockHashedActiveGeometryMap,
)
from .active_visualization import active_snapshot_points_and_colors
from .active_geometry_io import (
    load_active_geometry_npz,
    save_active_geometry_npz,
    save_active_geometry_snapshot_npz,
)
from .belief import (
    SemanticBelief,
    VoxelBeliefState,
    probability_to_log_odds,
    update_semantic_belief,
)
from .depth_evidence import (
    DepthObservationState,
    classify_depth_residual,
    update_occupancy_belief,
)
from .global_map import PersistentGlobalVoxelMap
from .global_map_io import load_global_voxel_map_npz, save_global_voxel_map_npz
from .ply import (
    aggregate_colored_surface_voxels,
    save_colored_points_ply,
    save_surface_voxels_ply,
)
from .spatial_hash import (
    SparseVoxelHash,
    VoxelKey,
    VoxelObservationRef,
    voxel_key,
)
from .io import load_voxelized_objects_npz, save_voxelized_objects_npz
from .surface import voxelize_object_surface
from .types import VoxelGridSpec, VoxelizedObject

__all__ = [
    "VoxelGridSpec",
    "ActiveGeometryBlock",
    "ActiveGeometrySnapshot",
    "BlockHashedActiveGeometryMap",
    "active_snapshot_points_and_colors",
    "load_active_geometry_npz",
    "save_active_geometry_npz",
    "save_active_geometry_snapshot_npz",
    "VoxelKey",
    "VoxelObservationRef",
    "VoxelizedObject",
    "SemanticBelief",
    "VoxelBeliefState",
    "probability_to_log_odds",
    "update_semantic_belief",
    "DepthObservationState",
    "classify_depth_residual",
    "update_occupancy_belief",
    "PersistentGlobalVoxelMap",
    "load_global_voxel_map_npz",
    "save_global_voxel_map_npz",
    "aggregate_colored_surface_voxels",
    "save_colored_points_ply",
    "save_surface_voxels_ply",
    "SparseVoxelHash",
    "load_voxelized_objects_npz",
    "save_voxelized_objects_npz",
    "voxel_indices_to_world_centers",
    "world_points_to_voxel_indices",
    "voxel_key",
    "voxelize_object_surface",
]
