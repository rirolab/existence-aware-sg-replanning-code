"""Deterministic ON/IN inference from world object boxes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .aabb import WorldAABB
from .obb import WorldOBB, contains_point, footprint, polygon_area, footprint_intersection_area, intersection_volume


RelationName = Literal["on", "in"]


@dataclass(frozen=True)
class SpatialRelationConfig:
    """Geometry thresholds ported from the established scene-graph system."""

    min_relation_confidence: float = 0.55
    on_evidence_reliability: float = 0.95
    in_evidence_reliability: float = 0.95
    on_gap_sigma_above_m: float = 0.04
    on_gap_sigma_penetration_m: float = 0.05
    in_bottom_clearance_fraction: float = 0.20
    in_min_clearance_modifier: float = 0.80
    relation_ambiguity_margin: float = 0.10
    max_pair_center_distance_xy_m: float = 0.50
    direct_parent_specificity_weight: float = 0.35
    ancestor_suppression_min_xy_coverage: float = 0.65
    countertop_fallback_only: bool = True
    countertop_label: str = "countertop"
    refrigerator_height_rule_label: str = ""
    refrigerator_top_band_m: float = 0.04
    # (parent label, relations) split into a lower (1) and upper (2) level at
    # half the parent height, for approach poses in the robot integration
    # (shelf tiers via ON, fridge tiers via IN); the graph itself is unchanged.
    two_level_labels: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def validate(self) -> None:
        unit_interval = {
            "min_relation_confidence": self.min_relation_confidence,
            "on_evidence_reliability": self.on_evidence_reliability,
            "in_evidence_reliability": self.in_evidence_reliability,
            "in_min_clearance_modifier": self.in_min_clearance_modifier,
            "relation_ambiguity_margin": self.relation_ambiguity_margin,
            "ancestor_suppression_min_xy_coverage": (
                self.ancestor_suppression_min_xy_coverage
            ),
        }
        for name, value in unit_interval.items():
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
        positive = {
            "refrigerator_top_band_m": self.refrigerator_top_band_m,
            "on_gap_sigma_above_m": self.on_gap_sigma_above_m,
            "on_gap_sigma_penetration_m": self.on_gap_sigma_penetration_m,
            "in_bottom_clearance_fraction": self.in_bottom_clearance_fraction,
            "max_pair_center_distance_xy_m": self.max_pair_center_distance_xy_m,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if (
            not np.isfinite(self.direct_parent_specificity_weight)
            or self.direct_parent_specificity_weight < 0.0
        ):
            raise ValueError(
                "direct_parent_specificity_weight must be finite and non-negative"
            )
        if not str(self.countertop_label).strip():
            raise ValueError("countertop_label must be non-empty")
        for label, relations in self.two_level_labels:
            # YAML reads a bare `on` as True; relation names must be quoted.
            if not str(label).strip() or not relations or any(r not in ("on", "in") for r in relations):
                raise ValueError("two_level_labels maps a label to quoted relations: on/in")


def load_spatial_relation_config(path: str | Path) -> SpatialRelationConfig:
    """Load deterministic relation thresholds from a YAML file."""

    try:
        import yaml
    except ImportError as error:  # pragma: no cover - deployment dependency
        raise ImportError("PyYAML is required for spatial relation config") from error
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(
        payload.get("spatial_relations"), dict
    ):
        raise ValueError("relation config must contain spatial_relations")
    values = payload["spatial_relations"]
    defaults = SpatialRelationConfig()
    config = SpatialRelationConfig(
        min_relation_confidence=float(values.get(
            "min_relation_confidence", defaults.min_relation_confidence
        )),
        on_evidence_reliability=float(values.get(
            "on_evidence_reliability", defaults.on_evidence_reliability
        )),
        in_evidence_reliability=float(values.get(
            "in_evidence_reliability", defaults.in_evidence_reliability
        )),
        on_gap_sigma_above_m=float(values.get(
            "on_gap_sigma_above_m", defaults.on_gap_sigma_above_m
        )),
        on_gap_sigma_penetration_m=float(values.get(
            "on_gap_sigma_penetration_m", defaults.on_gap_sigma_penetration_m
        )),
        in_bottom_clearance_fraction=float(values.get(
            "in_bottom_clearance_fraction",
            defaults.in_bottom_clearance_fraction,
        )),
        in_min_clearance_modifier=float(values.get(
            "in_min_clearance_modifier", defaults.in_min_clearance_modifier
        )),
        relation_ambiguity_margin=float(values.get(
            "relation_ambiguity_margin", defaults.relation_ambiguity_margin
        )),
        max_pair_center_distance_xy_m=float(values.get(
            "max_pair_center_distance_xy_m",
            defaults.max_pair_center_distance_xy_m,
        )),
        direct_parent_specificity_weight=float(values.get(
            "direct_parent_specificity_weight",
            defaults.direct_parent_specificity_weight,
        )),
        ancestor_suppression_min_xy_coverage=float(values.get(
            "ancestor_suppression_min_xy_coverage",
            defaults.ancestor_suppression_min_xy_coverage,
        )),
        countertop_fallback_only=bool(values.get(
            "countertop_fallback_only", defaults.countertop_fallback_only
        )),
        refrigerator_height_rule_label=str(values.get("refrigerator_height_rule_label", "")),
        refrigerator_top_band_m=float(values.get("refrigerator_top_band_m", defaults.refrigerator_top_band_m)),
        two_level_labels=tuple((str(label), tuple(str(r) for r in relations))
                               for label, relations in (values.get("two_level_labels") or {}).items()),
        countertop_label=str(values.get(
            "countertop_label", defaults.countertop_label
        )),
    )
    config.validate()
    return config


@dataclass(frozen=True)
class RelationFeatures:
    vertical_gap: float
    contact: float
    xy_coverage: float
    parent_coverage: float
    parent_specificity: float
    volume_containment: float
    bottom_clearance: float
    refrigerator_height_rule: float = 0.0  # +1 ON, -1 IN, 0 ordinary scoring

    def to_dict(self) -> dict[str, float]:
        return {
            name: float(getattr(self, name))
            for name in self.__dataclass_fields__
        }


@dataclass(frozen=True)
class RelationCandidate:
    child_id: str
    relation: RelationName
    parent_id: str
    score: float
    direct_parent_score: float
    features: RelationFeatures
    geometry_scores: dict[str, float] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "child": self.child_id,
            "relation": self.relation,
            "parent": self.parent_id,
            "score": float(self.score),
            "direct_parent_score": float(self.direct_parent_score),
            "features": self.features.to_dict(),
            "geometry_scores": self.geometry_scores,
        }


@dataclass(frozen=True)
class SpatialRelationEdge:
    child_id: str
    relation: RelationName
    parent_id: str
    score: float
    direct_parent_score: float
    features: RelationFeatures
    ambiguous: bool = False
    suppressed_ancestor_ids: tuple[str, ...] = ()
    geometry_scores: dict[str, float] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "child": self.child_id,
            "relation": self.relation,
            "parent": self.parent_id,
            "score": float(self.score),
            "direct_parent_score": float(self.direct_parent_score),
            "ambiguous": bool(self.ambiguous),
            "suppressed_ancestor_parents": list(self.suppressed_ancestor_ids),
            "ancestor_suppressed": bool(self.suppressed_ancestor_ids),
            "features": self.features.to_dict(),
            "geometry_scores": self.geometry_scores,
        }


@dataclass(frozen=True)
class SpatialRelationResult:
    edges: tuple[SpatialRelationEdge, ...]
    candidates: tuple[RelationCandidate, ...]
    cycle_removed_edges: tuple[SpatialRelationEdge, ...] = ()


def _extent(box: WorldAABB) -> np.ndarray:
    return np.maximum(box.max_xyz - box.min_xyz, 0.0)


def _intersection_extent(child: WorldAABB, parent: WorldAABB) -> np.ndarray:
    return np.maximum(
        np.minimum(child.max_xyz, parent.max_xyz)
        - np.maximum(child.min_xyz, parent.min_xyz),
        0.0,
    )


def geometry_features(
    child: WorldAABB,
    parent: WorldAABB,
    config: SpatialRelationConfig = SpatialRelationConfig(),
) -> RelationFeatures:
    """Measure the common geometry evidence used by ON and IN."""

    if not isinstance(child, WorldAABB) or not isinstance(parent, WorldAABB):
        raise TypeError("child and parent must be WorldAABB instances")
    config.validate()
    child_size = _extent(child)
    parent_size = _extent(parent)
    intersection = _intersection_extent(child, parent)
    child_area = max(float(child_size[0] * child_size[1]), 1e-9)
    parent_area = max(float(parent_size[0] * parent_size[1]), 1e-9)
    intersection_area = float(intersection[0] * intersection[1])
    oriented = isinstance(child, WorldOBB) or isinstance(parent, WorldOBB)
    if oriented:
        child_area = max(polygon_area(footprint(child)), 1e-9)
        parent_area = max(polygon_area(footprint(parent)), 1e-9)
        intersection_area = footprint_intersection_area(child, parent)
    xy_coverage = float(np.clip(intersection_area / child_area, 0.0, 1.0))
    parent_coverage = float(np.clip(intersection_area / parent_area, 0.0, 1.0))
    parent_specificity = float(np.sqrt(parent_coverage) * xy_coverage)

    child_volume = max(child.volume, 1e-9)
    overlap_volume = intersection_volume(child, parent) if oriented else float(np.prod(intersection))
    volume_containment = float(
        np.clip(overlap_volume / child_volume, 0.0, 1.0)
    )
    vertical_gap = float(child.min_xyz[2] - parent.max_xyz[2])
    contact_sigma = (
        config.on_gap_sigma_above_m
        if vertical_gap >= 0.0
        else config.on_gap_sigma_penetration_m
    )
    contact = float(np.exp(-0.5 * (vertical_gap / contact_sigma) ** 2))
    parent_height = max(float(parent_size[2]), 1e-9)
    bottom_clearance = float(np.clip(
        (float(child.min_xyz[2]) - float(parent.min_xyz[2]))
        / (config.in_bottom_clearance_fraction * parent_height),
        0.0,
        1.0,
    ))
    return RelationFeatures(
        vertical_gap=vertical_gap,
        contact=contact,
        xy_coverage=xy_coverage,
        parent_coverage=parent_coverage,
        parent_specificity=parent_specificity,
        volume_containment=volume_containment,
        bottom_clearance=bottom_clearance,
    )


def _weighted_geometric_mean(
    values: tuple[float, ...], weights: tuple[float, ...]
) -> float:
    values_array = np.asarray(values, dtype=np.float64)
    weights_array = np.asarray(weights, dtype=np.float64)
    if np.any(values_array <= 0.0):
        return 0.0
    weights_array /= max(float(weights_array.sum()), 1e-9)
    return float(np.exp(np.sum(
        weights_array * np.log(np.clip(values_array, 1e-12, 1.0))
    )))


def relation_confidences(
    child: WorldAABB,
    parent: WorldAABB,
    config: SpatialRelationConfig = SpatialRelationConfig(),
) -> tuple[dict[RelationName, float], RelationFeatures]:
    """Compute comparable deterministic confidence for ON and IN."""

    features = geometry_features(child, parent, config)
    on_fit = _weighted_geometric_mean(
        (features.contact, features.xy_coverage), (0.5, 0.5)
    )
    in_fit = _weighted_geometric_mean(
        (features.xy_coverage, features.volume_containment), (0.5, 0.5)
    )
    clearance_modifier = config.in_min_clearance_modifier + (
        1.0 - config.in_min_clearance_modifier
    ) * features.bottom_clearance
    scores = {
        "on": float(np.clip(
            on_fit * config.on_evidence_reliability, 0.0, 1.0
        )),
        "in": float(np.clip(
            in_fit * clearance_modifier * config.in_evidence_reliability,
            0.0,
            1.0,
        )),
    }
    # Demo-only rule: center HEIGHT relative to the fridge roof, never radial
    # distance. A transition band keeps the ordinary scores near the boundary.
    if (config.refrigerator_height_rule_label
            and parent.label == config.refrigerator_height_rule_label
            and features.xy_coverage >= config.ancestor_suppression_min_xy_coverage):
        gap = float(child.center_xyz[2] - parent.max_xyz[2])
        band = config.refrigerator_top_band_m
        if -band <= gap <= 3 * config.on_gap_sigma_above_m:
            scores["in"] = 0.0
            features = replace(features, refrigerator_height_rule=1.0)
        elif (gap < -2 * band and parent.min_xyz[2] <= child.center_xyz[2]
              and features.volume_containment > 0.0):
            scores["on"] = 0.0
            features = replace(features, refrigerator_height_rule=-1.0)
    return scores, features


def _direct_parent_score(
    score: float, features: RelationFeatures, config: SpatialRelationConfig
) -> float:
    return float(np.clip(
        score
        + config.direct_parent_specificity_weight
        * features.parent_specificity,
        0.0,
        1.0,
    ))


def _resolve_cycles(
    edges: list[SpatialRelationEdge],
) -> tuple[list[SpatialRelationEdge], list[SpatialRelationEdge]]:
    resolved = list(edges)
    removed: list[SpatialRelationEdge] = []
    while True:
        edge_by_child = {edge.child_id: edge for edge in resolved}
        parent_by_child = {
            child_id: edge.parent_id for child_id, edge in edge_by_child.items()
        }
        cycle: list[str] | None = None
        globally_visited: set[str] = set()
        for start in sorted(parent_by_child):
            if start in globally_visited:
                continue
            path: list[str] = []
            path_index: dict[str, int] = {}
            node = start
            while node in parent_by_child:
                if node in path_index:
                    cycle = path[path_index[node]:]
                    break
                if node in globally_visited:
                    break
                path_index[node] = len(path)
                path.append(node)
                node = parent_by_child[node]
            globally_visited.update(path)
            if cycle:
                break
        if not cycle:
            return resolved, removed
        weakest = min(
            (edge_by_child[node] for node in cycle),
            key=lambda edge: (
                edge.direct_parent_score,
                edge.child_id,
                edge.relation,
                edge.parent_id,
            ),
        )
        removed.append(weakest)
        resolved = [
            edge for edge in resolved if edge.child_id != weakest.child_id
        ]


def infer_spatial_relations(
    boxes: tuple[WorldAABB, ...] | list[WorldAABB],
    config: SpatialRelationConfig = SpatialRelationConfig(),
    *,
    receptacle_capabilities: dict[str, tuple[str, ...]] | None = None,
) -> SpatialRelationResult:
    """Infer a parent among allowed predicates.

    Two allowed predicates retain their individual scores. An ON-only parent
    also accepts IN evidence as ON; an IN-only parent never takes ON evidence.
    None preserves unrestricted ON/IN; absent or empty capabilities disable
    that parent.
    """

    config.validate()
    objects = tuple(boxes)
    if any(not isinstance(box, WorldAABB) for box in objects):
        raise TypeError("boxes must contain only WorldAABB instances")
    by_id = {box.object_id: box for box in objects}
    if len(by_id) != len(objects):
        raise ValueError("WorldAABB object IDs must be unique")

    candidates_by_child: dict[str, list[RelationCandidate]] = {}
    all_candidates: list[RelationCandidate] = []
    for child in objects:
        child_candidates: list[RelationCandidate] = []
        for parent in objects:
            if child.object_id == parent.object_id:
                continue
            if parent.label != config.countertop_label:
                distance_xy = float(np.linalg.norm(
                    child.center_xyz[:2] - parent.center_xyz[:2]
                ))
                if distance_xy > config.max_pair_center_distance_xy_m:
                    continue
            confidences, features = relation_confidences(child, parent, config)
            mapped_confidences = confidences
            if receptacle_capabilities is not None:
                allowed = tuple(name for name in ("on", "in")
                                if name in receptacle_capabilities.get(parent.label, ()))
                if not allowed:
                    continue
                # Capabilities filter predicates. One direction is relabelled:
                # an ON-only open support (shelf) holding the child inside its
                # box is ON it (tiers are not distinguished). ON evidence never
                # becomes IN (bowls, 2026-10-14).
                mapped_confidences = {name: confidences[name] for name in allowed}
                if allowed == ("on",):
                    mapped_confidences["on"] = max(confidences["on"], confidences.get("in", 0.0))
            for relation_name, score in mapped_confidences.items():
                if score <= 0.0:
                    continue
                candidate = RelationCandidate(
                    child_id=child.object_id,
                    relation=relation_name,
                    parent_id=parent.object_id,
                    score=score,
                    direct_parent_score=_direct_parent_score(
                        score, features, config
                    ),
                    features=features,
                    geometry_scores=dict(confidences),
                )
                # Keep weak candidates for diagnostics, never let their
                # specificity bonus outrank a candidate above the score gate.
                if score >= config.min_relation_confidence:
                    child_candidates.append(candidate)
                all_candidates.append(candidate)
        candidates_by_child[child.object_id] = child_candidates

    def confident_ancestor_ids(object_id: str) -> set[str]:
        visited: set[str] = set()
        pending = [object_id]
        while pending:
            current = pending.pop()
            for candidate in candidates_by_child.get(current, ()):
                if candidate.score < config.min_relation_confidence:
                    continue
                if candidate.parent_id in visited or candidate.parent_id == object_id:
                    continue
                visited.add(candidate.parent_id)
                pending.append(candidate.parent_id)
        return visited

    selected_edges: list[SpatialRelationEdge] = []
    for child in objects:
        candidates = list(candidates_by_child[child.object_id])
        candidates_by_parent: dict[str, list[RelationCandidate]] = {}
        for candidate in candidates:
            candidates_by_parent.setdefault(candidate.parent_id, []).append(candidate)
        suppressed_parent_ids: set[str] = set()
        for candidate in candidates:
            if candidate.score < config.min_relation_confidence:
                continue
            features = candidate.features
            # A child whose centre lies inside the intermediate box (potato in
            # a pot) keeps that hierarchy even when a mask spill lowers its
            # footprint coverage below the gate (T09_C05, 2026-11-03).
            centred = contains_point(by_id[candidate.parent_id], child.center_xyz)
            if (
                (features.xy_coverage < config.ancestor_suppression_min_xy_coverage
                 and not centred)
                or features.parent_coverage > features.xy_coverage + 1e-9
            ):
                continue
            for ancestor_id in confident_ancestor_ids(candidate.parent_id):
                ancestor_candidates = candidates_by_parent.get(ancestor_id, ())
                if not ancestor_candidates:
                    continue
                # A valid intermediate support is the immediate parent even
                # when its ancestor has a higher contact/containment score.
                # Compare support footprints, not child-dependent specificity:
                # partial child overlap must not reverse the hierarchy.
                parent = by_id[candidate.parent_id]
                ancestor = by_id[ancestor_id]
                parent_area = polygon_area(footprint(parent))
                ancestor_area = polygon_area(footprint(ancestor))
                if parent_area >= ancestor_area - 1e-9:
                    continue
                suppressed_parent_ids.add(ancestor_id)
        candidates = [
            candidate for candidate in candidates
            if candidate.parent_id not in suppressed_parent_ids
        ]
        if config.countertop_fallback_only:
            concrete = [
                candidate for candidate in candidates
                if by_id[candidate.parent_id].label != config.countertop_label
                and candidate.score >= config.min_relation_confidence
            ]
            if concrete:
                candidates = concrete
        if not candidates:
            continue
        candidates.sort(
            key=lambda candidate: (
                candidate.direct_parent_score,
                candidate.score,
                candidate.parent_id,
                candidate.relation,
            ),
            reverse=True,
        )
        best = candidates[0]
        if best.score < config.min_relation_confidence:
            continue
        margin = (
            best.direct_parent_score - candidates[1].direct_parent_score
            if len(candidates) > 1 else best.direct_parent_score
        )
        selected_edges.append(SpatialRelationEdge(
            child_id=best.child_id,
            relation=best.relation,
            parent_id=best.parent_id,
            score=best.score,
            direct_parent_score=best.direct_parent_score,
            features=best.features,
            ambiguous=margin < config.relation_ambiguity_margin,
            suppressed_ancestor_ids=tuple(sorted(suppressed_parent_ids)),
            geometry_scores=best.geometry_scores,
        ))

    resolved, removed = _resolve_cycles(selected_edges)
    return SpatialRelationResult(
        edges=tuple(resolved),
        candidates=tuple(all_candidates),
        cycle_removed_edges=tuple(removed),
    )
