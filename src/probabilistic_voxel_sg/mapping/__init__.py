"""Object registry, occupancy evidence, and voxel-map state."""
from .ownership import MaskOwnershipResult, resolve_mask_ownership

__all__ = ["MaskOwnershipResult", "resolve_mask_ownership"]
