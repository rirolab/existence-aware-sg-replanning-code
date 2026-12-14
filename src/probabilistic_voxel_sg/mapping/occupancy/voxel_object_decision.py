"""Legacy object absence evidence from updated voxel posterior votes.

Voxel likelihood fitting stays in gaussian_uniform_likelihood.py. This rule
uses counts of fresh negative observations on low-belief voxels, never an
object depth median or object-level likelihood.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class VoxelObjectDecision:
    absent_fraction: float
    log_odds_evidence: float


def voxel_votes_to_object_evidence(
    *, absent_voxel_count: int, reference_voxel_count: int,
    updated_voxel_count: int, apply_object_evidence: bool,
    minimum_absent_fraction: float, negative_evidence_scale: float,
) -> VoxelObjectDecision:
    # Occluded/invalid voxels remain in the whole-reference denominator.
    fraction = absent_voxel_count / max(reference_voxel_count, 1)
    evidence = (-negative_evidence_scale * fraction
                if apply_object_evidence and updated_voxel_count > 0
                and fraction >= minimum_absent_fraction else 0.0)
    return VoxelObjectDecision(fraction, evidence)
