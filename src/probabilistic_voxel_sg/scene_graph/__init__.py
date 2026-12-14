"""Scene-graph geometry derived from persistent probabilistic object maps."""

from .aabb import WorldAABB, object_submap_world_aabb, world_voxel_points_aabb
from .obb import WorldOBB
from .final_geometry import FinalWorldGeometry, finalize_world_geometry
from .spatial_relations import (
    RelationCandidate,
    RelationFeatures,
    SpatialRelationConfig,
    SpatialRelationEdge,
    SpatialRelationResult,
    geometry_features,
    infer_spatial_relations,
    load_spatial_relation_config,
    relation_confidences,
)

__all__ = [
    "RelationCandidate",
    "RelationFeatures",
    "SpatialRelationConfig",
    "SpatialRelationEdge",
    "SpatialRelationResult",
    "FinalWorldGeometry",
    "WorldAABB",
    "WorldOBB",
    "finalize_world_geometry",
    "geometry_features",
    "infer_spatial_relations",
    "load_spatial_relation_config",
    "object_submap_world_aabb",
    "relation_confidences",
    "world_voxel_points_aabb",
]
