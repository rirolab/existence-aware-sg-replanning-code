"""Object-local geometry that moves through the world with a persistent ID."""

from .map import (
    MovableObjectMap,
    ObjectSubmap,
    ObjectSubmapConfig,
    ObjectSubmapDepthUpdate,
    ObjectSubmapEmpiricalEvidenceUpdate,
    ObjectSubmapMaskDepthUpdate,
    ObjectSubmapSnapshot,
    ObjectSubmapUpdate,
)
from .visibility import (
    ObjectVisibility,
    object_visibility_probability,
    occlusion_protected_position,
)

__all__ = [
    "MovableObjectMap",
    "ObjectSubmap",
    "ObjectSubmapConfig",
    "ObjectSubmapDepthUpdate",
    "ObjectSubmapEmpiricalEvidenceUpdate",
    "ObjectSubmapMaskDepthUpdate",
    "ObjectSubmapSnapshot",
    "ObjectSubmapUpdate",
    "ObjectVisibility",
    "object_visibility_probability",
    "occlusion_protected_position",
]
