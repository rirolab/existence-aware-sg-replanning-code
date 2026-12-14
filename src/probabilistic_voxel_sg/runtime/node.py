"""Deployable ROS RGB-D mapping fed only by current model inference."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import hashlib
import math
from uuid import uuid4
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import Any

import numpy as np
from probabilistic_voxel_sg.geometry.input.rgb_rectification import RGBRectifier
from probabilistic_voxel_sg.runtime.perception_lookahead import PerceptionLookahead
from probabilistic_voxel_sg.mapping.object_belief.registration_reference import RegistrationReferenceBuffer
from probabilistic_voxel_sg.geometry.bbox_height import (
    BBoxTopCalibrator, lower_bbox_top, movable_exclusion_mask,
)
from probabilistic_voxel_sg.holding.grasp_geometry import measure_grasp_geometry, inner_surface_tree, measure_map_projection
from probabilistic_voxel_sg.holding.live_bridge import LiveContactBridge, apply_held_relation
from probabilistic_voxel_sg.holding.wrist_contact import build_inner_finger_contact_bands, build_jaw_corridor
from probabilistic_voxel_sg.scene_graph.observation_bootstrap import ObservationAABBBootstrap
from probabilistic_voxel_sg.scene_graph.lifecycle import scene_graph_active

from probabilistic_voxel_sg.core import (
    CameraIntrinsics,
    CameraPose,
    Detection2D,
    InstanceMask,
    ObjectPointCloud,
    RGBDFrame,
)
from probabilistic_voxel_sg.geometry import (
    WorkspaceCalibrator,
    filter_workspace_points,
    load_instance_depth_component_config,
    load_workspace_calibration_config,
    load_robot_body_occlusion_config,
    mask_overlap_ratio,
    RobotBodyOcclusion,
    select_instance_depth_component,
)
from probabilistic_voxel_sg.mapping.registry import (
    MovableObjectCandidateRegistrar,
    MovableObjectObservation,
    load_candidate_registration_config,
    load_scene_object_config,
)
from probabilistic_voxel_sg.mapping.submap import (
    ObjectSubmap,
    ObjectSubmapSnapshot,
    object_visibility_probability,
)
from probabilistic_voxel_sg.mapping.occupancy import (
    project_old_map_to_depth,
)
from probabilistic_voxel_sg.mapping.object_belief import (
    ObjectDepthBeliefConfig, evaluate_object_depth, should_remove_object,
)
from probabilistic_voxel_sg.mapping.object_belief.startup_observation_buffer import (
    StartupBufferConfig, StartupObservationBuffer,
)
from probabilistic_voxel_sg.mapping.object_belief.startup_rgbd_buffer import StartupRGBDBuffer
from probabilistic_voxel_sg.mapping.object_belief.reference_config import ReferenceConfig
from probabilistic_voxel_sg.mapping.ownership import (
    exclude_receptacle_foreground_masks,
    resolve_mask_ownership,
)
from probabilistic_voxel_sg.mapping.robust_pose import RobustPoseFilter
from probabilistic_voxel_sg.mapping.motion import (
    apply_motion_consistency_weight,
    bbox_motion_diagnostics,
    bbox_iou,
    direct_track_motion_evidence,
    fast_relocalization_weight,
    motion_consistency_probability,
    pose_and_shape_measurement_weights,
    projected_mask_overlap,
)
from probabilistic_voxel_sg.mapping.container_height import ContainerHeightCalibrator
from probabilistic_voxel_sg.scene_graph.object_boxes import ObjectBoxTracker, load_object_box_config
from probabilistic_voxel_sg.scene_graph import (
    SpatialRelationConfig,
    WorldAABB,
    finalize_world_geometry,
    infer_spatial_relations,
    load_spatial_relation_config,
)
from probabilistic_voxel_sg.perception.online import LivePerceptionClient
from probabilistic_voxel_sg.perception.online.person_mask import (
    dilate_person_mask,
    foreground_occlusion_probability,
    load_foreground_occlusion_config,
    reliable_observation_probability,
)
from probabilistic_voxel_sg.geometry.input import (
    OakBagTopics,
    decode_oak_depth_16uc1,
    resolve_transform_chain,
    transform_components_to_matrix,
)
from probabilistic_voxel_sg.holding import (
    HoldingGate,
    HoldingTelemetryWriter,
    align_wrist_depth_to_color,
    configured_wrist_camera_tf_bridge,
    draw_oak_gripper_evidence_overlay,
    load_holding_gate_config,
    measure_wrist_object_geometry,
    named_joint_position,
    WristRGBDBuffer,
)
from probabilistic_voxel_sg.geometry.lifting import InsufficientDepthError, lift_instance_to_world
from probabilistic_voxel_sg.visualization.image import bgr_to_rgb8, create_rgb8_image
from probabilistic_voxel_sg.visualization.aabb import create_aabb_marker_array
from probabilistic_voxel_sg.visualization.object_colors import object_color_rgb
from probabilistic_voxel_sg.visualization.pointcloud import (
    camera_frontmost_indices,
    create_colored_pointcloud2,
)

from .latest_queue import LatestValueQueue
from .status_log import StatusRunLogger
from .debug_capture import DebugCaptureControl, DEBUG_CAPTURE_TOPIC, MAJOR_OBJECT_EVENTS
from .projection_debug import draw_projected_depth_overlay
from .lifting_debug import draw_lifting_pipeline_board
from .robot_head_exclusion import (
    RobotHeadExclusion,
    draw_robot_head_exclusion_overlay,
    load_robot_head_exclusion_config,
)


_PACKAGE_ROOT = Path(__file__).resolve().parents[3]


def _stamp_seconds(message: Any) -> float:
    return float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9


# A confirmed association farther than this from the filtered position resets
# the pose to the measurement; a far measurement repeated within the second
# distance on the next frame counts as confirmed (one depth outlier does not).
RELOCATION_SNAP_M = 0.10
RELOCATION_REPEAT_M = 0.03


def relocation_snap(measurement, position, pending, *, confirmed, pose_weight):
    """Return (reset the pose to the measurement, far measurement kept for the next frame)."""
    far = np.linalg.norm(measurement - position) > RELOCATION_SNAP_M
    repeated = pending is not None and np.linalg.norm(measurement - pending) <= RELOCATION_REPEAT_M
    snap = bool(far and pose_weight > 0.0 and (confirmed or repeated))
    return snap, (np.asarray(measurement, dtype=float).copy() if far and not snap else None)


def build_spatial_relation_status(
    aabbs: tuple[WorldAABB, ...] | list[WorldAABB],
    config: SpatialRelationConfig,
    *,
    receptacle_capabilities: dict[str, tuple[str, ...]] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Return JSON-ready selected edges and auditable candidate diagnostics."""

    result = infer_spatial_relations(
        aabbs, config, receptacle_capabilities=receptacle_capabilities
    )
    boxes = {box.object_id: box for box in aabbs}
    levels = dict(config.two_level_labels)
    edges = []
    for edge in result.edges:
        item = edge.to_dict()
        parent, child = boxes[edge.parent_id], boxes[edge.child_id]
        if edge.relation in levels.get(parent.label, ()):
            # Child centre below the parent's half height is level 1, else 2.
            middle = (parent.min_xyz[2] + parent.max_xyz[2]) / 2
            item["level"] = 1 if (child.min_xyz[2] + child.max_xyz[2]) / 2 < middle else 2
        edges.append(item)
    return (
        edges,
        {
            "candidate_count": len(result.candidates),
            "candidates": [candidate.to_dict() for candidate in result.candidates],
            "cycle_removed_edges": [
                edge.to_dict() for edge in result.cycle_removed_edges
            ],
        },
    )


def geometry_instance_mask_or_none(
    box_xyxy: tuple[float, float, float, float],
    label: str,
    detector_score: float,
    mask: np.ndarray,
) -> InstanceMask | None:
    """Build a liftable mask, or preserve an empty occluded observation."""

    geometry_mask = np.asarray(mask, dtype=bool)
    if not np.any(geometry_mask):
        return None
    return InstanceMask(
        Detection2D(box_xyxy, label, detector_score), geometry_mask
    )


@dataclass
class LiveObjectGeometry:
    object_id: str
    label: str
    submap: ObjectSubmap
    position_world_m: np.ndarray
    last_track_id: int
    last_seen_frame: int
    last_seen_timestamp_s: float
    retired: bool = False
    reference_required_for_publication: bool = False
    aabb_bootstrap: ObservationAABBBootstrap = field(default_factory=ObservationAABBBootstrap)
    object_box_tracker: ObjectBoxTracker = field(default_factory=ObjectBoxTracker)
    box_observation_points: np.ndarray | None = field(default=None, repr=False)
    box_observation_frame: int = -1
    last_mask_pixels: int = 0
    last_valid_depth_pixels: int = 0
    shape_updated: bool = False
    geometry_update_reason: str = "never_observed"
    geometry_recovery_diagnostic: dict | None = None
    pose_filter: RobustPoseFilter | None = None
    depth_measurement_weight: float | None = None
    visibility_probability: float | None = None
    field_of_view_fraction: float | None = None
    valid_depth_fraction: float | None = None
    mean_empty_probability: float | None = None
    occlusion_probability: float | None = None
    geometry_support_probability: float | None = None
    empty_space_probability: float | None = None
    negative_existence_evidence: float | None = None
    empirical_object_log_odds_evidence: float | None = None
    empirical_reference_voxel_count: int | None = None
    empirical_reference_snapshot: ObjectSubmapSnapshot | None = None
    object_belief_reference_pose: np.ndarray | None = None
    empirical_valid_voxel_coverage: float | None = None
    empirical_object_evidence_gated: bool = False
    object_depth_belief: dict | None = None
    deferred_absence_evidence: list[float] = field(default_factory=list)
    shadow_deferred_absence_evidence: list[float] = field(default_factory=list, repr=False)
    pending_relocation_m: np.ndarray | None = field(default=None, repr=False)
    pose_relocated_frame: int = -1
    shape_strengthened_voxel_count: int | None = None
    shape_weakened_voxel_count: int | None = None
    shape_occluded_voxel_count: int | None = None
    depth_projected_median_m: float | None = None
    depth_measured_median_m: float | None = None
    depth_residual_median_m: float | None = None
    depth_residual_p10_m: float | None = None
    depth_residual_p90_m: float | None = None
    surface_probability: float | None = None
    negative_depth_evidence: float | None = None
    lifted_point_count: int | None = None
    integrated_voxel_count: int | None = None
    allocated_voxel_count: int | None = None
    lifting_debug_jpeg: str | None = None
    receptacle_role: str = "none"
    raw_mask_pixels: int = 0
    foreground_excluded_pixels: int = 0
    foreign_object_mask_pixels: int = 0
    foreign_object_margin_pixels: int = 0
    final_geometry_mask_pixels: int = 0
    geometry_responsibility_support: float | None = None
    geometry_measurement_weight: float | None = None
    direct_motion_evidence: float | None = None
    old_projection_overlap: float | None = None
    raw_old_projection_overlap: float | None = None
    workspace_countertop_removed_points: int = 0
    workspace_sink_removed_points: int = 0
    workspace_geometry_hidden: bool = False
    workspace_stale_voxel_removed_count: int = 0
    robot_head_hidden_voxel_count: int = 0
    depth_component_input_pixels: int = 0
    depth_component_retained_pixels: int = 0
    depth_component_reason: str = "not_available"
    robot_body_overlap_ratio: float = 0.0
    human_overlap_ratio: float = 0.0
    depth_occlusion_probability: float | None = None
    foreground_occlusion_probability: float | None = None
    reliable_observation_probability: float | None = None
    effective_direct_motion_evidence: float | None = None
    visible_old_projection_overlap: float | None = None
    fast_relocalization_weight: float = 0.0
    last_raw_detector_mask: np.ndarray | None = None
    last_raw_detector_box_xyxy: tuple[float, float, float, float] | None = None
    temporal_raw_mask_overlap: float | None = None
    temporal_bbox_overlap: float | None = None
    temporal_2d_overlap: float | None = None
    direct_motion_displacement_m: float | None = None
    direct_motion_displacement_evidence: float | None = None
    direct_motion_identity_continuity: float | None = None
    reliable_bbox_xyxy: tuple[float, float, float, float] | None = None
    last_reliable_bbox_xyxy: tuple[float, float, float, float] | None = None
    current_bbox_xyxy: tuple[float, float, float, float] | None = None
    bbox_reference_update_weight: float | None = None
    persistent_memory_updated: bool = False
    bbox_center_displacement_ratio: float | None = None
    bbox_scale_change: float | None = None
    bbox_motion_probability: float | None = None
    motion_consistency_probability: float | None = None
    pose_weight_before_2d_motion_consistency: float | None = None
    pose_weight_after_2d_motion_consistency: float | None = None
    container_height_calibrator: ContainerHeightCalibrator | None = None
    bbox_top_calibrator: BBoxTopCalibrator | None = None
    container_height_excluded_points: int = 0
    geometry_recovery: LiveObjectGeometry | None = field(default=None, repr=False)

    @property
    def needs_geometry_recovery(self) -> bool:
        return (not self.retired and self.submap.active_voxel_count == 0
                and (self.aabb_bootstrap.handed_off
                     or (self.empirical_reference_snapshot is not None
                         and self.empirical_reference_snapshot.voxel_count > 0)))

    def pose(self) -> np.ndarray:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = self.position_world_m
        return transform

    def pause_missing_evidence(self, *, confirmed_observation: bool) -> None:
        """Clear frame diagnostics, not episode memory for tentative matches.

        A reassociation hypothesis or holding state only pauses absence checks.
        Only an authorised observation with usable geometry ends the episode.
        Voxel beliefs and object existence evidence are never reset here.
        """
        self.empty_space_probability = None
        self.field_of_view_fraction = None
        self.valid_depth_fraction = None
        self.mean_empty_probability = None
        self.negative_existence_evidence = None
        self.empirical_object_log_odds_evidence = None
        if confirmed_observation and self.submap.active_voxel_count > 0:
            self.empirical_reference_voxel_count = None
            self.empirical_reference_snapshot = None
            self.object_belief_reference_pose = None
        self.empirical_valid_voxel_coverage = None
        self.empirical_object_evidence_gated = False
        self.negative_depth_evidence = None


def prepare_geometry_recovery(
    item: LiveObjectGeometry, *, confirmed_observation: bool,
    points_world: np.ndarray | None, position_world_m: np.ndarray | None,
    track_id: int, frame_index: int, timestamp_s: float,
) -> LiveObjectGeometry | None:
    """Stage a clean map while the old pose and absence reference remain intact."""
    if not item.needs_geometry_recovery:
        return None
    item.geometry_recovery_diagnostic = {
        "frame_index": frame_index, "confirmed_observation": bool(confirmed_observation),
        "point_count": 0 if points_world is None else len(points_world),
        "state": "waiting", "reason": "observation_not_authorized",
    }
    if not confirmed_observation:
        return None
    if (points_world is None or len(points_world) == 0
            or position_world_m is None or not np.isfinite(points_world).all()
            or not np.isfinite(position_world_m).all()):
        item.geometry_recovery_diagnostic["reason"] = "invalid_points_or_pose"
        return None
    if item.geometry_recovery is None or item.geometry_recovery.last_track_id != track_id:
        item.geometry_recovery = LiveObjectGeometry(
            object_id=item.object_id, label=item.label,
            submap=ObjectSubmap(item.object_id, item.label,
                                voxel_size_m=item.submap.voxel_size_m, config=item.submap.config),
            position_world_m=np.array(position_world_m, copy=True),
            last_track_id=track_id, last_seen_frame=frame_index,
            last_seen_timestamp_s=timestamp_s,
            reference_required_for_publication=item.reference_required_for_publication,
            pose_filter=RobustPoseFilter(position_world_m, timestamp_s),
            receptacle_role=item.receptacle_role,
            container_height_calibrator=(None if item.container_height_calibrator is None
                                         else replace(item.container_height_calibrator)),
            bbox_top_calibrator=(None if item.bbox_top_calibrator is None
                                 else replace(item.bbox_top_calibrator)),
        )
    item.geometry_recovery_diagnostic["reason"] = "awaiting_fusion"
    return item.geometry_recovery


def geometry_recovery_status(item: LiveObjectGeometry, frame_index: int) -> dict | None:
    """Report only current-frame diagnostics; never repeat old weights as new evidence."""
    diagnostic = item.geometry_recovery_diagnostic
    if diagnostic is not None and diagnostic.get("frame_index") == frame_index:
        return dict(diagnostic)
    if item.geometry_recovery is not None:
        return {"frame_index": frame_index, "state": "waiting",
                "reason": "recovery_not_attempted_this_frame"}
    return None


def commit_geometry_recovery(
    objects: dict[str, LiveObjectGeometry], archives: dict[str, LiveObjectGeometry],
    object_id: str, **geometry_options,
) -> bool:
    """Swap only after normal fusion creates active, publishable geometry."""
    old = objects[object_id]
    fresh = old.geometry_recovery
    if fresh is None:
        return False
    diagnostic = old.geometry_recovery_diagnostic
    if diagnostic is not None:
        diagnostic.update(
            allocated_voxel_count=fresh.submap.allocated_voxel_count,
            active_voxel_count=fresh.submap.active_voxel_count,
            shape_weight=fresh.geometry_measurement_weight,
            foreground_occlusion_probability=fresh.foreground_occlusion_probability,
            reason="no_active_voxels",
        )
    if fresh.submap.active_voxel_count == 0:
        return False
    snapshot = fresh.submap.snapshot()
    final = finalize_world_geometry(object_id, fresh.label, snapshot.points_world(fresh.pose()),
                                    snapshot.voxel_size_m, **geometry_options)
    if final.aabb is None:
        if diagnostic is not None:
            diagnostic["reason"] = "invalid_final_aabb"
        return False
    old.geometry_recovery = None
    # The accepted association is reconciled by the belief update below, which
    # must still audit the discarded escrow even if geometry was rebuilt.
    fresh.deferred_absence_evidence = list(old.deferred_absence_evidence)
    fresh.shadow_deferred_absence_evidence = list(old.shadow_deferred_absence_evidence)
    archives[object_id] = old
    objects[object_id] = fresh
    fresh.geometry_update_reason = "confirmed_geometry_rebuilt"
    if diagnostic is not None:
        diagnostic.update(state="committed", reason="geometry_ready")
        fresh.geometry_recovery_diagnostic = dict(diagnostic)
    return True


def retire_deleted_geometry(
    item: LiveObjectGeometry, registrar: MovableObjectCandidateRegistrar, *,
    active_probability: float, voxel_evidence: float,
    evidence_source: str = "voxel_absence",
) -> bool:
    """Detach past geometry only when fresh removal evidence crosses the threshold."""
    if (item.retired or voxel_evidence >= 0.
            or registrar.registered_object(item.object_id).existence_probability >= active_probability):
        return False
    registrar.retire_object(item.object_id)
    item.retired = True
    item.geometry_recovery = None
    item.shape_updated = False
    item.geometry_update_reason = f"retired_after_{evidence_source}"
    return True


def archive_reactivated_geometry(
    objects: dict[str, LiveObjectGeometry], archives: dict[str, LiveObjectGeometry],
    reactivated_object_ids: tuple[str, ...],
) -> None:
    """Keep the last retired map for diagnostics; first-registration code rebuilds."""
    for object_id in reactivated_object_ids:
        item = objects.get(object_id)
        if item is not None:
            if not item.retired:
                raise ValueError("reactivation cannot replace live geometry")
            archives[object_id] = objects.pop(object_id)


def update_object_depth_belief(
    item: LiveObjectGeometry, registrar: MovableObjectCandidateRegistrar, frame: RGBDFrame,
    *, config: ObjectDepthBeliefConfig, exclusion_mask: np.ndarray | None,
    protected: bool, confirmed_observation: bool,
    prepared_evidence: tuple | None = None,
    shadow_log_odds: dict[str, float] | None = None,
    minimum_combined_evidence_nats: float | None = None,
    associated_reset_log_odds: float | None = None,
    held: bool = False,
    reassociation_hypothesis: bool = False,
    directly_associated: bool = False,
    reassociation_confirmed: bool = False,
    observation_gate_reason: str | None = None,
) -> None:
    """One geometric (depth residual) existence update, also testable without ROS."""
    if prepared_evidence is not None and prepared_evidence[0].object_id != item.object_id:
        raise ValueError("prepared depth evidence belongs to a different object")
    if minimum_combined_evidence_nats is not None and (
        not np.isfinite(minimum_combined_evidence_nats) or minimum_combined_evidence_nats >= 0
    ):
        raise ValueError("combined evidence lower bound must be finite and negative")
    if associated_reset_log_odds is not None and (
        not np.isfinite(associated_reset_log_odds)
        or not 0.0 < associated_reset_log_odds <= registrar.config.maximum_absolute_log_odds
    ):
        raise ValueError("association reset log-odds must be positive and within the belief bound")
    if item.retired:
        item.object_depth_belief = {"gate_reason": "retired", "log_odds_evidence": 0.0,
                                   "fit_status": config.fit_status}
        return
    escrow = (item.deferred_absence_evidence if shadow_log_odds is None
              else item.shadow_deferred_absence_evidence)
    defer = (config.defer_reassociation_absence_evidence and protected and reassociation_hypothesis
             and not (directly_associated or reassociation_confirmed or confirmed_observation or held))
    applied_deltas, discarded_deltas = [], []
    applied_reason = discarded_reason = None
    if escrow:
        discarded_reason = ("reassociation_confirmed" if reassociation_confirmed else
                            "direct_association" if directly_associated else
                            "confirmed_observation" if confirmed_observation else
                            "disabled" if not config.defer_reassociation_absence_evidence else None)
        if discarded_reason is not None:
            discarded_deltas = list(escrow)
            escrow.clear()
        elif not reassociation_hypothesis:
            applied_reason = "hypothesis_ended_without_confirmation"
            applied_deltas = list(escrow)
            escrow.clear()
    deferred_delta = math.fsum(applied_deltas)

    def deferred_status():
        return {"deferred_absence_evidence": list(escrow),
                "deferred_evidence_applied": applied_reason,
                "deferred_evidence_applied_deltas": applied_deltas,
                "deferred_evidence_discarded": discarded_reason,
                "deferred_evidence_discarded_deltas": discarded_deltas}

    if (protected and not defer) or observation_gate_reason is not None:
        before = registrar.registered_object(item.object_id).existence_log_odds
        before = shadow_log_odds.get(item.object_id, before) if shadow_log_odds is not None else before
        reinitialized = (associated_reset_log_odds is not None and confirmed_observation
                         and not held and observation_gate_reason is None)
        after = (float(associated_reset_log_odds) if reinitialized else
                 float(np.clip(before + deferred_delta, -registrar.config.maximum_absolute_log_odds,
                               registrar.config.maximum_absolute_log_odds)))
        if reinitialized or applied_deltas:
            if shadow_log_odds is None:
                registrar.apply_object_depth_evidence(item.object_id, log_odds_evidence=after-before)
            else:
                # A shadow reset must never modify live registry or geometry.
                shadow_log_odds[item.object_id] = after
        probability = float(1/(1+np.exp(-after)))
        gate_reason = observation_gate_reason or ("associated_or_held" if associated_reset_log_odds is None else
                       "confirmed_association_reset" if reinitialized else
                       "held_protection" if held else "association_protection")
        posterior = {"log_odds_before": before, "log_odds_after": after,
            "probability_persisted": probability, "probability_removed": 1-probability,
            "existence_reinitialized": reinitialized,
            "reinitialization_log_odds_delta": after-before if reinitialized else 0.,
            "measurement_timestamp_s": frame.timestamp_s,
            "mode": "shadow" if shadow_log_odds is not None else "apply",
            "applied_log_odds_evidence": deferred_delta, **deferred_status()}
        item.pause_missing_evidence(confirmed_observation=confirmed_observation and not held)
        item.depth_residual_median_m = None
        item.object_depth_belief = {
            "gate_reason": gate_reason, "log_odds_evidence": 0.0,
            "fit_status": config.fit_status, **posterior,
        }
        if defer:
            escrow.append(0.0)  # The ordinary observation gate supplies no likelihood.
            item.object_depth_belief.update(deferred_status())
        if shadow_log_odds is None and should_remove_object(after, deferred_delta,
                                                           deletion_log_odds=config.deletion_log_odds):
            retire_deleted_geometry(item, registrar,
                active_probability=1.0 / (1.0 + np.exp(-config.deletion_log_odds)),
                voxel_evidence=deferred_delta, evidence_source="deferred_absence")
        return
    if prepared_evidence is None and item.empirical_reference_snapshot is None:
        item.empirical_reference_snapshot = item.submap.snapshot()
        item.empirical_reference_voxel_count = item.empirical_reference_snapshot.voxel_count
    if prepared_evidence is None and item.object_belief_reference_pose is None:
        item.object_belief_reference_pose = item.pose().copy()
    evidence = (prepared_evidence[0] if prepared_evidence is not None else evaluate_object_depth(
        item.empirical_reference_snapshot, frame, T_world_object=item.object_belief_reference_pose,
        exclusion_mask=exclusion_mask, config=config,
    ))
    visibility = prepared_evidence[1] if prepared_evidence is not None else None
    if not np.isfinite(evidence.log_odds_evidence):
        raise ValueError("geometric evidence must be finite")
    total_evidence = float(evidence.log_odds_evidence)
    raw_total_evidence = total_evidence
    if minimum_combined_evidence_nats is not None:
        total_evidence = max(raw_total_evidence, minimum_combined_evidence_nats)
    evidence_policy = {"raw_combined_log_odds_evidence": raw_total_evidence,
        "minimum_combined_evidence_nats": minimum_combined_evidence_nats,
        "combined_evidence_limited": total_evidence != raw_total_evidence}
    # Bayesian justification: delay the SAME frame log likelihood ratios, rather
    # than dropping them. Conditional on "not re-associated", their sum gives
    # the no-protection posterior (before the usual practical belief clipping).
    # Keep signed deltas, including neutral gates and positive likelihoods.
    if defer:
        escrow.append(float(total_evidence))
    applied_evidence = deferred_delta + (0.0 if defer else total_evidence)
    before = registrar.registered_object(item.object_id).existence_log_odds
    # Escrow does not touch the registrar; release and this frame share one update.
    if defer:
        before = shadow_log_odds.get(item.object_id, before) if shadow_log_odds is not None else before
        after_log_odds = before
        after_probability = float(1/(1+np.exp(-before)))
    elif shadow_log_odds is None:
        after = registrar.apply_object_depth_evidence(
            item.object_id, log_odds_evidence=applied_evidence,
        )
        after_log_odds, after_probability = after.existence_log_odds, after.existence_probability
    else:
        # Shadow inference never changes the registrar, maps or Scene Graph.
        before = shadow_log_odds.get(item.object_id, before)
        after_log_odds = float(np.clip(before+applied_evidence,
            -registrar.config.maximum_absolute_log_odds,
            registrar.config.maximum_absolute_log_odds))
        shadow_log_odds[item.object_id] = after_log_odds
        after_probability = float(1/(1+np.exp(-after_log_odds)))
    item.object_depth_belief = {
        **evidence.to_dict(), "fit_status": config.fit_status,
        **({"visibility": visibility} if visibility is not None else {}),
        "combined_log_odds_evidence": total_evidence, **evidence_policy,
        "measurement_timestamp_s": frame.timestamp_s,
        "log_odds_before": before, "log_odds_after": after_log_odds,
        "probability_persisted": after_probability,
        "probability_removed": 1.0 - after_probability,
        "deferred": defer, "applied_log_odds_evidence": applied_evidence, **deferred_status(),
    }
    item.depth_residual_median_m = evidence.residual_median_m
    if shadow_log_odds is None and should_remove_object(after_log_odds, applied_evidence,
                            deletion_log_odds=config.deletion_log_odds):
        retire_deleted_geometry(
            item, registrar, active_probability=1.0 / (1.0 + np.exp(-config.deletion_log_odds)),
            voxel_evidence=applied_evidence,
            evidence_source="object_depth_absence",
        )


def prepare_object_absence_evidence(
    item, bootstrap, frame, exclusion_mask, *, objects, protected,
    confirmed_observation, directly_associated, held, defer,
):
    """Use the same calibrated anchor/gates during tentative-only protection."""
    if not bootstrap.ready:
        return None, "calibration_pending"
    if protected and (not confirmed_observation or held):
        if not directly_associated or held:
            bootstrap.pause_anchor(item.object_id, refresh_on_return=False)
    if not protected or defer:
        if defer or not hasattr(bootstrap, "miss_anchor"):
            bootstrap.pause_anchor(item.object_id)
        else:
            # Not detected this frame (not held/protected): a short detection
            # gap keeps reference stability (anchor_maximum_missed_frames).
            bootstrap.miss_anchor(item.object_id)
        prepared = bootstrap.evaluate(item, frame, exclusion_mask, objects=objects)
        if prepared is None:
            return None, "anchor_calibration_pending"
        return prepared, None
    return None, None


def build_parser() -> argparse.ArgumentParser:
    topics = OakBagTopics()
    parser = argparse.ArgumentParser(
        description="Map live Foundation-model observations; no replay JSON/NPZ input"
    )
    parser.add_argument("--scene-config", required=True)
    parser.add_argument("--registration-config", required=True)
    parser.add_argument(
        "--robot-head-config",
        type=Path,
        default=_PACKAGE_ROOT / "configs/geometry/robot_head_exclusion.yaml",
        help="startup calibration policy for the camera-fixed robot head",
    )
    parser.add_argument(
        "--workspace-calibration-config",
        type=Path,
        default=_PACKAGE_ROOT / "configs/geometry/workspace_calibration.yaml",
        help="startup countertop/sink calibration and point-feasibility policy",
    )
    parser.add_argument(
        "--spatial-relation-config",
        type=Path,
        default=_PACKAGE_ROOT / "configs/scene_graph/spatial_relations.yaml",
        help="deterministic WorldAABB ON/IN relation policy",
    )
    parser.add_argument(
        "--instance-depth-component-config",
        type=Path,
        default=_PACKAGE_ROOT / "configs/geometry/instance_depth_component.yaml",
        help="geometry-only MobileSAM mask depth-layer selection policy",
    )
    parser.add_argument(
        "--robot-body-config",
        type=Path,
        default=_PACKAGE_ROOT / "configs/geometry/robot_body_occlusion.yaml",
        help="URDF/TF robot-arm mask used only to protect 3-D geometry input",
    )
    parser.add_argument(
        "--foreground-occlusion-config",
        type=Path,
        default=_PACKAGE_ROOT / "configs/perception/foreground_occlusion.yaml",
        help="continuous robot/person foreground occlusion policy",
    )
    parser.add_argument(
        "--holding-gate-config",
        type=Path,
        default=_PACKAGE_ROOT / "configs/holding/holding_gate.yaml",
        help="PVSG-local joint/raw-evidence held lifecycle configuration",
    )
    parser.add_argument("--rgb-topic", default=topics.rgb)
    parser.add_argument("--rgb-input-geometry", choices=("raw", "rect"), default="rect")
    parser.add_argument("--depth-topic", default=topics.depth)
    parser.add_argument("--camera-info-topic", default=topics.camera_info)
    parser.add_argument("--fixed-frame", default="base_link")
    parser.add_argument("--camera-frame", default=topics.camera_frame)
    parser.add_argument("--perception-host", default="127.0.0.1")
    parser.add_argument("--perception-port", type=int, default=15991)
    parser.add_argument("--perception-timeout-s", type=float, default=3.0)
    parser.add_argument("--perception-lookahead", action=argparse.BooleanOptionalAction, default=False,
                        help="overlap one future detection with CPU mapping after startup (Ours only)")
    parser.add_argument("--voxel-size-m", type=float, default=0.01)
    parser.add_argument("--sync-slop-s", type=float, default=0.04)
    parser.add_argument("--active-object-probability", type=float, default=0.7)
    parser.add_argument("--full-status-log", action="store_true",
                        help="write the full status (relation candidates, boxes) to status.jsonl without debug images")
    parser.add_argument("--object-existence-config", type=Path,
                        default=_PACKAGE_ROOT / "configs/belief/object_existence.json",
                        help="fixed common Gaussian depth-residual likelihood and log-odds policy")
    parser.add_argument("--object-depth-belief-config", type=Path,
                        default=_PACKAGE_ROOT / "configs/belief/object_depth_belief.json",
                        help="depth-only object likelihood and decision policy; defaults are not fitted")
    parser.add_argument(
        "--receptacle-foreground-margin-px", type=int, default=3,
        help="pixel radius around detected contents for startup height calibration and container/support voxel fusion",
    )
    parser.add_argument(
        "--fast-relocalization-response-gain", type=float, default=2.0,
        help="multiplier for clear non-container direct-track pose updates",
    )
    parser.add_argument(
        "--container-height-calibration-observations", type=int, default=3,
        help="clean container observations used to calibrate its local height envelope",
    )
    parser.add_argument(
        "--container-height-margin-m", type=float, default=0.02,
        help="extra local height retained above and below a calibrated container shell",
    )
    parser.add_argument(
        "--debug-output-root",
        type=Path,
        default=Path("outputs/debug_runs"),
        help="directory where each live run stores status.jsonl and config copies",
    )
    parser.add_argument("--startup-observation-buffer", action="store_true",
                        help="capture startup movable RGB-D/masks for offline diagnostics only")
    parser.add_argument("--startup-observation-buffer-max-frames", type=int, default=16)
    parser.add_argument("--startup-observation-buffer-max-memory-mb", type=float, default=128.0)
    parser.add_argument("--startup-rgbd-buffer-max-frames", type=int, default=128)
    parser.add_argument("--startup-rgbd-buffer-max-memory-mb", type=float, default=256.0)
    debug_images = parser.add_mutually_exclusive_group()
    debug_images.add_argument(
        "--disable-debug-images",
        action="store_true",
        default=True,
        help="minimal logging (default): decision/timing summaries and events, no images",
    )
    debug_images.add_argument("--save-debug-images", dest="disable_debug_images", action="store_false",
                        help="enable per-frame debug images and detailed snapshot files")
    parser.add_argument("--startup-object-static-confirmed", action="store_true",
                        help="operator holds the initial scene static until task readiness; not automatic ground truth")
    parser.add_argument("--object-reference-config", type=Path,
                        default=_PACKAGE_ROOT / "configs/mapping/object_reference.json",
                        help="stability gates for capturing each object's RGB-D reference")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    startup_buffer_config = StartupBufferConfig(
        enabled=args.startup_observation_buffer,
        max_frames=args.startup_observation_buffer_max_frames,
        max_memory_mb=args.startup_observation_buffer_max_memory_mb,
    )
    startup_rgbd_config = StartupBufferConfig(
        enabled=args.startup_observation_buffer,
        max_frames=args.startup_rgbd_buffer_max_frames,
        max_memory_mb=args.startup_rgbd_buffer_max_memory_mb,
    )
    # The startup/association reference remains identical in both modes.
    object_depth_config = ObjectDepthBeliefConfig.from_json(args.object_depth_belief_config)
    bootstrap_config = ReferenceConfig.from_json(args.object_reference_config)
    if not args.startup_object_static_confirmed:
        raise ValueError("hold the scene static and pass --startup-object-static-confirmed")
    startup_buffer_config = replace(startup_buffer_config, enabled=True)
    if args.voxel_size_m <= 0.0 or args.sync_slop_s <= 0.0:
        raise ValueError("voxel-size-m and sync-slop-s must be positive")
    if args.receptacle_foreground_margin_px < 0:
        raise ValueError("receptacle-foreground-margin-px must be non-negative")
    if args.fast_relocalization_response_gain <= 0.0:
        raise ValueError("fast-relocalization-response-gain must be positive")
    if args.container_height_calibration_observations < 1:
        raise ValueError("container-height-calibration-observations must be positive")
    if args.container_height_margin_m < 0.0:
        raise ValueError("container-height-margin-m must be non-negative")
    scene_config_sha256 = hashlib.sha256(Path(args.scene_config).read_bytes()).hexdigest()
    scene = load_scene_object_config(args.scene_config)
    relation_capabilities = (None if scene.receptacle_capabilities is None
                             else dict(scene.receptacle_capabilities))
    if hashlib.sha256(Path(args.scene_config).read_bytes()).hexdigest() != scene_config_sha256:
        raise ValueError("scene config changed during startup; restart with a stable revision")
    mapping_session_id = uuid4().hex
    movable_labels = tuple(item.label for item in scene.movable_classes)
    receptacle_role_by_label = {
        item.label: item.receptacle_role for item in scene.movable_classes
    }
    default_submap_voxel_size_m = (
        args.voxel_size_m
        if scene.default_submap_voxel_size_m is None
        else scene.default_submap_voxel_size_m
    )
    submap_voxel_size_by_label = {
        item.label: (
            default_submap_voxel_size_m
            if item.submap_voxel_size_m is None
            else item.submap_voxel_size_m
        )
        for item in scene.movable_classes
    }
    structural_object_id_by_label = {
        item.label: item.object_id for item in scene.structures
    }
    # Structures are persistent scene-graph reference nodes.  Their geometry is
    # published separately by the initial structural-map stage, but their fixed
    # identities must already be visible to the live graph and relation layer.
    scene_structural_statuses = tuple({
        "object_id": item.object_id,
        "label": item.label,
        "role": item.role,
        "receptacle_role": item.receptacle_role,
        "fixed_identity": True,
        "visual_color_rgb": list(object_color_rgb(item.object_id)),
        "observed": None,
        "geometry_updated": False,
        "geometry_update_reason": "structural_reference",
        "existence_belief_source": "scene_config",
    } for item in scene.structures)
    registration_config = load_candidate_registration_config(args.registration_config)
    model_path = args.object_existence_config
    args.unassociated_likelihood_source = model_path
    existence_policy = json.loads(model_path.read_text())["policy"]
    registration_config = replace(registration_config,
        maximum_absolute_log_odds=existence_policy["maximum_absolute_log_odds"])
    robot_head_config = load_robot_head_exclusion_config(args.robot_head_config)
    workspace_config = load_workspace_calibration_config(
        args.workspace_calibration_config
    )
    spatial_relation_config = load_spatial_relation_config(
        args.spatial_relation_config
    )
    object_box_config = load_object_box_config(args.spatial_relation_config)
    if not workspace_config.enabled:
        raise ValueError("initial RGB-D references require workspace calibration enabled")
    instance_depth_config = load_instance_depth_component_config(
        args.instance_depth_component_config
    )
    robot_body_config = load_robot_body_occlusion_config(args.robot_body_config)
    foreground_occlusion_config = load_foreground_occlusion_config(
        args.foreground_occlusion_config
    )
    holding_gate_config = load_holding_gate_config(args.holding_gate_config)
    # ID association answers "is this the same image object?".  The YAML's
    # position_weight is 0 for live use: unstable depth must not split identity.
    registrar = MovableObjectCandidateRegistrar(
        movable_labels=movable_labels,
        config=registration_config,
        freeze_registered_existence=object_depth_config is not None,
    )
    try:
        import cv2
        import message_filters
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState, PointCloud2
        from realsense2_camera_msgs.msg import Extrinsics
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage
        from visualization_msgs.msg import MarkerArray
    except ImportError as error:
        raise ImportError("ROS 2 Humble, message_filters and OpenCV are required") from error

    class LiveObjectBeliefNode(Node):
        def __init__(self) -> None:
            super().__init__("pvsg_live_object_belief")
            output_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self._rgb_publisher = self.create_publisher(Image, "/pvsg/synchronized_rgb", output_qos)
            self._foreground_overlay_publisher = self.create_publisher(
                Image, "/pvsg/foreground_occlusion_overlay", output_qos
            )
            self._object_publisher = self.create_publisher(PointCloud2, "/pvsg/movable_object_voxels", output_qos)
            self._structure_publisher = self.create_publisher(
                PointCloud2, "/pvsg/structure_voxels", output_qos
            )
            self._camera_layer_publisher = self.create_publisher(
                PointCloud2, "/pvsg/movable_object_voxels_camera_layer", output_qos
            )
            self._aabb_publisher = self.create_publisher(
                MarkerArray, "/pvsg/object_aabbs", output_qos
            )
            self._status_publisher = self.create_publisher(String, "/pvsg/object_belief_status", output_qos)
            self._camera_info = None
            self._rgb_rectifier = RGBRectifier(args.rgb_input_geometry)
            self._camera_pose = None
            self._transforms: dict[tuple[str, str], np.ndarray] = {}
            self._static_transforms: dict[tuple[str, str], np.ndarray] = {}
            wrist_tf_bridge = configured_wrist_camera_tf_bridge(
                holding_gate_config.wrist_input
            )
            if wrist_tf_bridge is not None:
                bridge_edge, bridge_matrix = wrist_tf_bridge
                self._static_transforms[bridge_edge] = bridge_matrix
            self._transform_history: dict[tuple[str, str], list[tuple[int, np.ndarray]]] = {}
            self._queue: LatestValueQueue[tuple[Any, Any, float]] = LatestValueQueue()
            self._last_pipeline_queue_drops = 0
            self._last_processed_stamp_ns: int | None = None
            self._last_worker_start_s: float | None = None
            self._previous_status_io_ms: float | None = None
            self._stop = Event()
            self._frame_index = 0
            self._objects: dict[str, LiveObjectGeometry] = {}
            # Latest retired episode per ID, never queried for live geometry.
            self._archived_geometry: dict[str, LiveObjectGeometry] = {}
            self._mask_audit_by_object_id: dict[str, dict[str, int]] = {}
            self._workspace_filter_by_track_id: dict[int, tuple[int, int, bool]] = {}
            self._last_perception_error_s = float("-inf")
            self._perception = LivePerceptionClient(
                args.perception_host, args.perception_port, args.perception_timeout_s,
                vocabulary=scene.calibration_detection_labels,
                session_id=mapping_session_id,
            )
            self._perception_phase = "calibration"
            self._robot_head_exclusion = RobotHeadExclusion(robot_head_config)
            self._robot_body_occlusion = RobotBodyOcclusion(robot_body_config)
            self._holding_gate = HoldingGate(holding_gate_config)
            self._holding_contact = LiveContactBridge(holding_gate_config.contact_belief,
                accumulating_config=(holding_gate_config.accumulating_belief
                    if holding_gate_config.belief_mode == 'accumulating' else None))
            self._holding_release_pending = set()
            self._holding_gate_lock = Lock()
            self._wrist_lock = Lock()
            self._wrist_camera_info = None
            self._wrist_depth_info = None
            self._wrist_depth_to_color = None
            self._wrist_rgbd_buffer = WristRGBDBuffer()
            self._robot_head_debug_jpeg: str | None = None
            self._robot_head_failure_reported = False
            structural_labels = tuple(item.label for item in scene.structures)
            self._workspace_calibrator = WorkspaceCalibrator(
                workspace_config,
                structural_labels=structural_labels,
                sink_enabled=workspace_config.sink_label in structural_labels,
            )
            self._startup_observation_buffer = StartupObservationBuffer(startup_buffer_config, movable_labels)
            self._startup_rgbd_buffer = StartupRGBDBuffer(replace(
                startup_rgbd_config, enabled=startup_rgbd_config.enabled and workspace_config.enabled,
            ))
            self._fixed_structure_aabbs: tuple[WorldAABB, ...] | None = None
            self._fixed_structure_geometry_status: dict[
                str, dict[str, object]
            ] = {}
            self._workspace_debug_jpeg: str | None = None
            self._debug_object_state: dict[str, dict[str, Any]] = {}
            self._debug_capture = DebugCaptureControl(mapping_session_id, not args.disable_debug_images)
            self._debug_capture_frame = self._debug_capture.begin_frame()
            self._debug_images_enabled = self._debug_capture_frame["enabled"]
            self.create_subscription(String, DEBUG_CAPTURE_TOPIC, self._on_debug_capture, 10)
            self._status_log = StatusRunLogger(
                args.debug_output_root,
                scene_config=args.scene_config,
                registration_config=args.registration_config,
                workspace_config=args.workspace_calibration_config,
                spatial_relation_config=args.spatial_relation_config,
                instance_depth_config=args.instance_depth_component_config,
                robot_body_config=args.robot_body_config,
                foreground_occlusion_config=args.foreground_occlusion_config,
                unassociated_likelihood_source=args.unassociated_likelihood_source,
                object_existence_config=args.object_existence_config,
                object_reference_config=args.object_reference_config,
                startup_observation_buffer_config=startup_buffer_config.__dict__,
                startup_rgbd_buffer_config=self._startup_rgbd_buffer.config.__dict__,
            )
            from probabilistic_voxel_sg.mapping.object_belief.gaussian_common import GaussianCommon
            self._object_reference = GaussianCommon(
                config=bootstrap_config, scene=json.loads(Path(args.scene_config).read_text()),
                depth_config=object_depth_config,
                directory=self._status_log.run_dir / "object_reference", session_id=mapping_session_id,
                model_path=args.object_existence_config, perception_client=self._perception,
                minimum_detector_score=registration_config.minimum_new_object_score,
            )
            self._bootstrap_rgbd_buffer = StartupRGBDBuffer(replace(startup_rgbd_config, enabled=True))
            self._registration_references = RegistrationReferenceBuffer(
                bootstrap_config, self._object_reference._voxel_sizes)
            self._perception_lookahead = PerceptionLookahead()
            self._last_readiness_payload = None
            self._readiness_publish_lock = Lock()
            self.create_timer(.5, self._publish_readiness_progress)
            self._holding_telemetry = HoldingTelemetryWriter(
                self._status_log.run_dir / "holding_raw_features.jsonl"
            )
            self.create_subscription(CameraInfo, args.camera_info_topic, self._on_info, qos_profile_sensor_data)
            static_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(
                TFMessage, "/tf_static", lambda message: self._on_tf(message, static=True), static_qos
            )
            self.create_subscription(
                TFMessage, "/tf", lambda message: self._on_tf(message, static=False), qos_profile_sensor_data
            )
            if holding_gate_config.enabled:
                wrist_input = holding_gate_config.wrist_input
                self.create_subscription(
                    JointState,
                    holding_gate_config.joint_topic,
                    self._on_gripper_joint,
                    qos_profile_sensor_data,
                )
                self.create_subscription(
                    CameraInfo,
                    str(wrist_input["depth_info_topic"]),
                    self._on_wrist_depth_info,
                    qos_profile_sensor_data,
                )
                self.create_subscription(
                    Extrinsics,
                    str(wrist_input["depth_to_color_topic"]),
                    self._on_wrist_depth_to_color,
                    static_qos,
                )
                self.create_subscription(
                    CameraInfo,
                    str(wrist_input["rgb_info_topic"]),
                    self._on_wrist_info,
                    qos_profile_sensor_data,
                )
                wrist_rgb_sub = message_filters.Subscriber(
                    self, CompressedImage, str(wrist_input["rgb_topic"]),
                    qos_profile=qos_profile_sensor_data,
                )
                wrist_depth_sub = message_filters.Subscriber(
                    self, CompressedImage, str(wrist_input["depth_topic"]),
                    qos_profile=qos_profile_sensor_data,
                )
                self._wrist_sync = message_filters.ApproximateTimeSynchronizer(
                    [wrist_rgb_sub, wrist_depth_sub], queue_size=5, slop=args.sync_slop_s
                )
                self._wrist_sync.registerCallback(self._on_wrist_rgbd)
            rgb_sub = message_filters.Subscriber(self, CompressedImage, args.rgb_topic, qos_profile=qos_profile_sensor_data)
            depth_sub = message_filters.Subscriber(self, Image, args.depth_topic, qos_profile=qos_profile_sensor_data)
            self._sync = message_filters.ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=5, slop=args.sync_slop_s)
            self._sync.registerCallback(self._on_synchronized_rgbd)
            self._worker = Thread(target=self._run, name="pvsg-live-object-belief", daemon=True)
            self._worker.start()
            self.get_logger().info(
                "live foundation-model input enabled; no reassociation JSON, tracker JSONL, or mask NPZ is loaded"
            )
            self.get_logger().info(f"debug status run: {self._status_log.run_dir}")
            if object_depth_config is not None:
                self.get_logger().info(
                    f"object existence model={args.unassociated_likelihood_source}"
                )
            if robot_head_config.enabled:
                self.get_logger().info(
                    "robot-head depth exclusion: calibrating from startup frames"
                )
            if robot_body_config.enabled:
                self.get_logger().info(
                    "robot-body URDF exclusion: links="
                    + ",".join(self._robot_body_occlusion.link_names)
                )
            if workspace_config.enabled:
                self.get_logger().info(
                    "workspace calibration: collecting countertop/sink masks before mapping"
                )
            if holding_gate_config.enabled:
                self.get_logger().info(
                    "holding gate joint input: "
                    f"{holding_gate_config.joint_topic} "
                    f"({holding_gate_config.joint_name})"
                )

        def _on_synchronized_rgbd(self, rgb_message: Any, depth_message: Any) -> None:
            received_at_s = monotonic()
            capture_buffers = [buffer for buffer in (self._startup_rgbd_buffer, self._bootstrap_rgbd_buffer)
                               if buffer.capturing and not (buffer is self._bootstrap_rgbd_buffer
                                   and self._object_reference is not None
                                   and self._object_reference.status()["state"] in {"BINDING", "READY", "ERROR"})]
            if capture_buffers:
                try:
                    stamp_ns = int(rgb_message.header.stamp.sec)*1_000_000_000 + int(rgb_message.header.stamp.nanosec)
                    transforms = self._transforms_at_stamp(stamp_ns)
                    pose = resolve_transform_chain(
                        transforms, target_frame=args.fixed_frame, source_frame=args.camera_frame,
                    )
                    for buffer in capture_buffers:
                        buffer.capture_messages(
                            rgb_message, depth_message, camera_info=self._camera_info,
                            transforms=transforms, T_world_camera=pose,
                            fixed_frame=args.fixed_frame, camera_frame=args.camera_frame,
                            rgb_geometry=args.rgb_input_geometry, received_at_s=received_at_s,
                        )
                except (TypeError, ValueError) as error:
                    self.get_logger().warning(f"startup RGB-D capture skipped: {error}")
            self._queue.put_latest((rgb_message, depth_message, received_at_s))

        def _on_gripper_joint(self, message: Any) -> None:
            position = named_joint_position(message, holding_gate_config.joint_name)
            if position is None:
                return
            stamp = message.header.stamp
            stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
            if stamp_ns <= 0:
                stamp_ns = int(self.get_clock().now().nanoseconds)
            with self._holding_gate_lock:
                snapshot = self._holding_gate.observe_joint(stamp_ns, position)
                self._holding_contact.observe_motion(stamp_ns, snapshot)

        def _on_wrist_info(self, message: Any) -> None:
            with self._wrist_lock:
                self._wrist_camera_info = message

        def _on_wrist_depth_info(self, message: Any) -> None:
            with self._wrist_lock:
                self._wrist_depth_info = message

        def _on_wrist_depth_to_color(self, message: Any) -> None:
            with self._wrist_lock:
                self._wrist_depth_to_color = message

        def _on_wrist_rgbd(self, rgb_message: Any, depth_message: Any) -> None:
            with self._wrist_lock:
                self._wrist_rgbd_buffer.add(rgb_message, depth_message)

        @staticmethod
        def _decode_wrist_compressed_depth(message: Any) -> np.ndarray | None:
            """Decode ROS compressedDepth PNG, including its optional header."""
            encoded = bytes(message.data)
            for offset in (0, 12):
                if len(encoded) <= offset:
                    continue
                raw = cv2.imdecode(
                    np.frombuffer(encoded[offset:], dtype=np.uint8), cv2.IMREAD_UNCHANGED
                )
                if raw is not None and raw.ndim == 2 and raw.dtype == np.uint16:
                    depth = raw.astype(np.float32) * 0.001
                    depth[(raw == 0) | (raw == np.iinfo(np.uint16).max)] = 0.0
                    return depth
            return None

        def _prepare_wrist_geometry(self, *, stamp_ns: int):
            """Prepare one immutable-in-use wrist observation for this frame's candidates."""
            with self._wrist_lock:
                info = self._wrist_camera_info
                depth_info = self._wrist_depth_info
                depth_to_color = self._wrist_depth_to_color
                sample = self._wrist_rgbd_buffer.nearest(
                    stamp_ns,
                    max_age_ns=int(float(
                        holding_gate_config.wrist_input.get("max_rgbd_age_ms", 250.0)
                    ) * 1_000_000),
                )
            if info is None or sample is None:
                return (
                    {"available": False, "reason": "wrist_rgbd_or_info_time_match_unavailable"},
                    None,
                )
            rgb_message, depth_message = sample.rgb_message, sample.depth_message
            wrist_stamp_ns = sample.stamp_ns
            age_ms = abs(stamp_ns - wrist_stamp_ns) / 1e6
            wrist_raw = {
                "available": True,
                "rgbd_age_ms": age_ms,
                "rgb_frame_id": str(rgb_message.header.frame_id),
                "object_visibility": "not_segmented_in_wrist_image",
            }
            try:
                intrinsics = CameraIntrinsics.from_matrix(
                    np.asarray(info.k, dtype=np.float64).reshape(3, 3),
                    width=int(info.width), height=int(info.height),
                )
                depth = self._decode_wrist_compressed_depth(depth_message)
                if depth is not None and depth.shape != (intrinsics.height, intrinsics.width):
                    if depth_info is None or depth_to_color is None:
                        raise ValueError("wrist depth calibration unavailable")
                    depth_intrinsics = CameraIntrinsics.from_matrix(
                        np.asarray(depth_info.p, dtype=np.float64).reshape(3, 4)[:, :3],
                        width=int(depth_info.width), height=int(depth_info.height),
                    )
                    rotation = np.asarray(
                        depth_to_color.rotation, dtype=np.float64
                    ).reshape(3, 3, order="F")
                    depth = align_wrist_depth_to_color(
                        depth,
                        depth_intrinsics=depth_intrinsics,
                        color_intrinsics=intrinsics,
                        rotation_depth_to_color=rotation,
                        translation_depth_to_color_m=np.asarray(
                            depth_to_color.translation, dtype=np.float64
                        ),
                    )
                transforms = self._wrist_transforms_at_stamp(wrist_stamp_ns)
                wrist_from_world = resolve_transform_chain(
                    transforms,
                    target_frame=str(holding_gate_config.wrist_input["color_optical_frame"]),
                    source_frame=args.fixed_frame,
                )
                fingertips = {}
                for side, link_name in dict(
                    holding_gate_config.wrist_input["contact_tip_links"]
                ).items():
                    fixed_from_tip = resolve_transform_chain(
                        transforms, target_frame=args.fixed_frame, source_frame=str(link_name)
                    )
                    if fixed_from_tip is not None:
                        fingertips[str(side)] = fixed_from_tip[:3, 3]
                jaw_corridor = None
                finger_mask = None
                surface_tree = None
                if wrist_from_world is not None:
                    camera_from_links = {}
                    for link in holding_gate_config.wrist_input["contact_tip_links"].values():
                        matrix = resolve_transform_chain(transforms,
                            target_frame=str(holding_gate_config.wrist_input["color_optical_frame"]),
                            source_frame=str(link))
                        if matrix is not None:
                            camera_from_links[str(link)] = matrix
                    tips = holding_gate_config.wrist_input["contact_tip_links"]
                    if len(camera_from_links) == 2:
                        finger_points = []
                        for side in ("left", "right"):
                            link = str(tips[side])
                            local = self._robot_body_occlusion._points_by_link[link]
                            matrix = camera_from_links[link]
                            finger_points.append(local @ matrix[:3, :3].T + matrix[:3, 3])
                        surface_tree = inner_surface_tree(*finger_points)
                        masks = [np.isfinite(self._robot_body_occlusion._predicted_depth(
                            intrinsics, camera_from_links, (intrinsics.height, intrinsics.width),
                            link_names=[str(tips[side])])) for side in ("left", "right")]
                        bands = build_inner_finger_contact_bands(*masks, dilation_px=0)
                        finger_mask = masks[0] | masks[1]
                        if bands is not None:
                            jaw_corridor = build_jaw_corridor(bands["left_inner_edge"],
                                bands["right_inner_edge"], margin_px=3)
                jaw_polygon = []
                if jaw_corridor is not None:
                    contours, _ = cv2.findContours(jaw_corridor.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        jaw_polygon = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 2, True).reshape(-1, 2).tolist()
                return wrist_raw, {
                    "jaw_polygon_uv": jaw_polygon,
                    "finger_mask": finger_mask,
                    "inner_surface_tree": surface_tree,
                    "jaw_corridor": jaw_corridor,
                    "wrist_from_world": wrist_from_world,
                    "intrinsics": intrinsics,
                    "depth_m": depth,
                    "fingertip_positions_world_m": fingertips,
                }
            except (TypeError, ValueError) as error:
                wrist_raw["decode_or_geometry_error"] = str(error)
                return wrist_raw, None

        def _wrist_geometry_for_object(self, *, object_position_world_m, prepared):
            wrist_raw, context = prepared
            wrist_raw = dict(wrist_raw)
            if context is None:
                return wrist_raw, {
                    "available": False,
                    "reason": wrist_raw.get("reason", "wrist_geometry_error"),
                }
            try:
                geometry = measure_wrist_object_geometry(
                    object_position_world_m=object_position_world_m,
                    **{key: value for key, value in context.items() if key not in ("jaw_corridor", "jaw_polygon_uv", "inner_surface_tree", "finger_mask")}
                )
                geometry["one_shot_tf_edges_allowed"] = True
                return wrist_raw, geometry
            except (TypeError, ValueError) as error:
                wrist_raw["decode_or_geometry_error"] = str(error)
                return wrist_raw, {"available": False, "reason": "wrist_geometry_error"}

        def _holding_snapshot(self) -> dict[str, object]:
            with self._holding_gate_lock:
                return self._holding_contact.result or self._holding_gate.snapshot()

        def _pipeline_diagnostics(
            self,
            rgb_message: Any,
            depth_message: Any,
            *,
            enqueued_at_s: float,
            worker_started_s: float,
        ) -> dict[str, float | int | None]:
            """Measure sampling/drop latency without changing queue behaviour."""

            stats = self._queue.stats()
            rgb_stamp_ns = (
                int(rgb_message.header.stamp.sec) * 1_000_000_000
                + int(rgb_message.header.stamp.nanosec)
            )
            depth_stamp_ns = (
                int(depth_message.header.stamp.sec) * 1_000_000_000
                + int(depth_message.header.stamp.nanosec)
            )
            sensor_gap_ms = (
                None
                if self._last_processed_stamp_ns is None
                else (rgb_stamp_ns - self._last_processed_stamp_ns) / 1e6
            )
            worker_gap_ms = (
                None
                if self._last_worker_start_s is None
                else (worker_started_s - self._last_worker_start_s) * 1e3
            )
            dropped_since_previous = stats.dropped - self._last_pipeline_queue_drops
            self._last_pipeline_queue_drops = stats.dropped
            self._last_processed_stamp_ns = rgb_stamp_ns
            self._last_worker_start_s = worker_started_s
            return {
                "synchronized_pairs_submitted": stats.submitted,
                "queue_frames_consumed": stats.consumed,
                "queue_frames_dropped": stats.dropped,
                "queue_drops_since_previous_processed": dropped_since_previous,
                "queue_drop_fraction": stats.dropped / max(1, stats.submitted),
                "queue_age_ms": max(0.0, (worker_started_s - enqueued_at_s) * 1e3),
                "rgb_depth_stamp_skew_ms": abs(rgb_stamp_ns - depth_stamp_ns) / 1e6,
                "processed_sensor_gap_ms": sensor_gap_ms,
                "effective_processed_hz": (
                    None
                    if sensor_gap_ms is None or sensor_gap_ms <= 0.0
                    else 1000.0 / sensor_gap_ms
                ),
                "worker_start_gap_ms": worker_gap_ms,
                "ros_input_age_ms": (
                    self.get_clock().now().nanoseconds - rgb_stamp_ns
                ) / 1e6,
                "previous_status_io_ms": self._previous_status_io_ms,
            }

        def destroy_node(self):
            self._stop.set()
            self._worker.join(timeout=5.0)
            self._perception_lookahead.close()
            if self._object_reference is not None:
                self._object_reference.close(timeout=5)
            if self._startup_rgbd_buffer.capturing:
                self._startup_rgbd_buffer.finish(
                    self._status_log.run_dir / "startup_rgbd_inputs",
                    metadata={"mapping_session_id": mapping_session_id,
                              "scene_config_sha256": scene_config_sha256,
                              "startup_incomplete": True, "workspace_ready": self._workspace_ready()},
                )
            if not self._startup_rgbd_buffer.wait(timeout=5.0):
                self.get_logger().warning("startup RGB-D export is still pending at shutdown")
            if self._startup_observation_buffer.status()["state"] == "capturing":
                self._startup_observation_buffer.finish(
                    self._status_log.run_dir / "startup_observations",
                    metadata={"mapping_session_id": mapping_session_id,
                              "scene_config_sha256": scene_config_sha256,
                              "fixed_frame": args.fixed_frame,
                              "startup_incomplete": True,
                              "workspace_ready": self._workspace_ready()},
                )
            if not self._startup_observation_buffer.wait(timeout=5.0):
                self.get_logger().warning("startup observation export is still pending at shutdown")
            self._holding_telemetry.close()
            self._status_log.close()
            return super().destroy_node()

        def _record_object_debug_events(
            self, status: dict[str, Any], bgr: np.ndarray
        ) -> list[dict[str, object]]:
            """Store sparse, reviewable evidence when an object state changes."""

            events: list[dict[str, object]] = []
            frame_index = int(status["frame_index"])
            for item_status in status.get("objects", ()):  # one row per object
                object_id = str(item_status["object_id"])
                previous = self._debug_object_state.get(object_id)
                probability = float(item_status["existence_probability"])
                position = np.asarray(item_status["position_world_m"], dtype=np.float64)
                voxel_count = int(item_status["local_active_voxel_count"])
                active = bool(item_status.get("scene_graph_active", probability >= args.active_object_probability))
                event_type: str | None = None
                reason = ""
                previous_event_frame = -10_000 if previous is None else int(previous["last_event_frame"])

                if previous is None:
                    event_type, reason = "object_added", "registered object first appears in live state"
                elif bool(previous["active"]) != active:
                    event_type = "object_activated" if active else "object_deletion_candidate"
                    reason = "existence belief crossed active threshold"
                else:
                    movement_m = float(np.linalg.norm(position - previous["position_world_m"]))
                    belief_delta = probability - float(previous["existence_probability"])
                    previous_voxels = int(previous["voxel_count"])
                    voxel_delta = voxel_count - previous_voxels
                    voxel_ratio = abs(voxel_delta) / max(1, previous_voxels)
                    if movement_m >= 0.08:
                        event_type, reason = "object_moved", f"position changed by {movement_m:.3f} m"
                    elif abs(belief_delta) >= 0.20 and frame_index - previous_event_frame >= 20:
                        event_type, reason = "belief_changed", f"existence belief changed by {belief_delta:+.3f}"
                    elif (
                        bool(item_status["geometry_updated"])
                        and voxel_ratio >= 0.25
                        and frame_index - previous_event_frame >= 20
                    ):
                        event_type = "geometry_changed"
                        reason = f"active voxel count changed by {voxel_delta:+d}"

                last_event_frame = previous_event_frame
                if event_type is not None:
                    if self._debug_images_enabled and event_type in MAJOR_OBJECT_EVENTS and not status.get("review_rgb_jpeg"):
                        encoded, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if encoded:
                            status["review_rgb_jpeg"] = self._status_log.write_rgb_jpeg(frame_index, bytes(jpeg))
                    artifacts: dict[str, object] = {}
                    live_object = self._objects.get(object_id)
                    if live_object is not None and self._debug_images_enabled:
                        try:
                            artifacts = self._status_log.write_object_snapshot(
                                object_id=object_id,
                                frame_index=frame_index,
                                event_type=event_type,
                                snapshot=live_object.submap.snapshot(),
                                T_world_object=live_object.pose(),
                            )
                        except Exception as error:
                            artifacts = {"snapshot_error": f"{type(error).__name__}: {error}"}
                            self.get_logger().warning(
                                f"debug snapshot failed for {object_id}: {error}"
                            )
                    event = {
                        "frame_index": frame_index,
                        "frame_stamp_ns": status.get("frame_stamp_ns"),
                        "mapping_session_id": status.get("mapping_session_id"),
                        "timestamp_s": status.get("timestamp_s"),
                        "event_type": event_type,
                        "reason": reason,
                        "object_id": object_id,
                        "label": item_status["label"],
                        "existence_probability": probability,
                        "observed": item_status["observed"],
                        "tracker_track_id": item_status["tracker_track_id"],
                        "position_world_m": item_status["position_world_m"],
                        "local_active_voxel_count": voxel_count,
                        "geometry_update_reason": item_status["geometry_update_reason"],
                        "direct_motion_evidence": item_status["direct_motion_evidence"],
                        "effective_direct_motion_evidence": item_status.get(
                            "effective_direct_motion_evidence"
                        ),
                        "old_projection_overlap": item_status["old_projection_overlap"],
                        "raw_old_projection_overlap": item_status.get(
                            "raw_old_projection_overlap"
                        ),
                        "robot_body_overlap_ratio": item_status.get(
                            "robot_body_overlap_ratio"
                        ),
                        "human_overlap_ratio": item_status.get("human_overlap_ratio"),
                        "foreground_occlusion_probability": item_status.get(
                            "foreground_occlusion_probability"
                        ),
                        "reliable_observation_probability": item_status.get(
                            "reliable_observation_probability"
                        ),
                        "reassociation_probability": item_status["reassociation_probability"],
                        "negative_existence_evidence": item_status["negative_existence_evidence"],
                        "empirical_object_log_odds_evidence": item_status.get(
                            "empirical_object_log_odds_evidence"
                        ),
                        "review_rgb_jpeg": status.get("review_rgb_jpeg"),
                        "projection_debug_jpeg": status.get("projection_debug_jpeg"),
                        "artifacts": artifacts,
                        "world_aabb": item_status.get("world_aabb"),
                        "scene_graph": status.get("scene_graph", []),
                    }
                    self._status_log.write_event(event)
                    events.append({
                        "event_type": event_type,
                        "object_id": object_id,
                        "reason": reason,
                        "artifacts": artifacts,
                    })
                    last_event_frame = frame_index
                self._debug_object_state[object_id] = {
                    "existence_probability": probability,
                    "position_world_m": position,
                    "voxel_count": voxel_count,
                    "active": active,
                    "last_event_frame": last_event_frame,
                }
            return events

        def _on_info(self, message: Any) -> None:
            self._camera_info = message

        def _on_debug_capture(self, message: Any) -> None:
            try:
                self._debug_capture.request(json.loads(message.data))
            except (ValueError, TypeError) as error:
                self.get_logger().warning(f"debug capture request ignored: {error}")

        def _on_tf(self, message: Any, *, static: bool) -> None:
            for transform in message.transforms:
                translation = transform.transform.translation
                rotation = transform.transform.rotation
                edge = (transform.header.frame_id, transform.child_frame_id)
                matrix = transform_components_to_matrix(
                    (translation.x, translation.y, translation.z),
                    (rotation.x, rotation.y, rotation.z, rotation.w),
                )
                if static:
                    self._static_transforms[edge] = matrix
                    continue
                self._transforms[edge] = matrix
                stamp = transform.header.stamp
                stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
                history = self._transform_history.setdefault(edge, [])
                history.append((stamp_ns, matrix))
                if len(history) > 600:
                    del history[:-600]
            matrix = resolve_transform_chain(
                self._static_transforms | self._transforms,
                target_frame=args.fixed_frame,
                source_frame=args.camera_frame,
            )
            if matrix is not None:
                self._camera_pose = CameraPose(matrix)

        def _transforms_at_stamp(self, stamp_ns: int) -> dict[tuple[str, str], np.ndarray]:
            """Use only the newest dynamic TF at or before this RGB frame."""

            transforms = dict(self._static_transforms)
            max_age_ns = int(robot_body_config.max_tf_age_ms * 1_000_000)
            for edge, history in self._transform_history.items():
                candidate = next(
                    ((time_ns, matrix) for time_ns, matrix in reversed(history) if time_ns <= stamp_ns),
                    None,
                )
                if candidate is None:
                    continue
                time_ns, matrix = candidate
                if stamp_ns - time_ns <= max_age_ns:
                    transforms[edge] = matrix
            return transforms

        def _wrist_transforms_at_stamp(self, stamp_ns: int) -> dict[tuple[str, str], np.ndarray]:
            """Allow one-shot /tf camera mounts from the task2_10 bag.

            Camera mounting transforms are fixed but this bag recorded them on
            ``/tf`` once.  Repeated arm-joint transforms still use the normal
            timestamp and maximum-age rules.
            """
            transforms = self._transforms_at_stamp(stamp_ns)
            for edge, history in self._transform_history.items():
                if len(history) == 1:
                    transforms[edge] = history[0][1]
            return transforms

        def _workspace_ready(self) -> bool:
            return bool(
                self._workspace_calibrator.ready
                and (
                    not robot_head_config.enabled
                    or self._robot_head_exclusion.ready
                )
            )

        def _robot_body_camera_from_link(self, stamp_ns: int):
            transforms = self._transforms_at_stamp(stamp_ns)
            return {
                name: transform
                for name in self._robot_body_occlusion.link_names
                if (transform := resolve_transform_chain(
                    transforms,
                    target_frame=args.camera_frame,
                    source_frame=name,
                )) is not None
            }

        def _robot_body_masks(self, depth: np.ndarray, intrinsics, stamp_ns: int):
            """Build body and gripper masks using one frame-local TF result.

            The TF graph is already maintained for camera pose.  We resolve the
            same graph in the camera frame for each URDF body link; missing TF
            deliberately yields no mask instead of reusing an old arm pose.
            """
            if not robot_body_config.enabled:
                return None, np.zeros(depth.shape, dtype=bool)
            camera_from_link = self._robot_body_camera_from_link(stamp_ns)
            if len(camera_from_link) != len(self._robot_body_occlusion.link_names):
                return None, np.zeros(depth.shape, dtype=bool)
            body = self._robot_body_occlusion.mask(depth, intrinsics, camera_from_link)
            gripper_links = tuple(
                name for name in self._robot_body_occlusion.link_names
                if name.startswith("gripper_r_")
            )
            gripper = (
                self._robot_body_occlusion.raw_mask_for_links(
                    depth, intrinsics, camera_from_link, gripper_links,
                )
                if gripper_links else np.zeros(depth.shape, dtype=bool)
            )
            return body, gripper

        def _filter_workspace_cloud(
            self, cloud: ObjectPointCloud | None, track_id: int
        ) -> ObjectPointCloud | None:
            """Remove only impossible under-counter/sink points before mapping."""

            if cloud is None or self._workspace_calibrator.model is None:
                self._workspace_filter_by_track_id[int(track_id)] = (0, 0, False)
                return cloud
            result = filter_workspace_points(
                cloud.points_world, self._workspace_calibrator.model,
                pixels_uv=cloud.pixels_uv,
            )
            self._workspace_filter_by_track_id[int(track_id)] = (
                result.countertop_removed_count,
                result.sink_removed_count,
                bool(len(cloud.points_world) and not len(result.kept_indices)),
            )
            if not len(result.kept_indices):
                return None
            indices = result.kept_indices
            return ObjectPointCloud(
                points_world=cloud.points_world[indices],
                pixels_uv=cloud.pixels_uv[indices],
                colors_rgb=cloud.colors_rgb[indices],
                detection=cloud.detection,
                frame_id=cloud.frame_id,
            )

        @staticmethod
        def _filter_cloud_by_point_mask(
            cloud: ObjectPointCloud | None, keep: np.ndarray
        ) -> ObjectPointCloud | None:
            """Keep an index-aligned point subset, preserving the 2-D detection."""

            if cloud is None:
                return None
            indices = np.flatnonzero(np.asarray(keep, dtype=bool))
            if not len(indices):
                return None
            return ObjectPointCloud(
                points_world=cloud.points_world[indices],
                pixels_uv=cloud.pixels_uv[indices],
                colors_rgb=cloud.colors_rgb[indices],
                detection=cloud.detection,
                frame_id=cloud.frame_id,
            )

        def _structural_statuses(self) -> tuple[dict[str, object], ...]:
            """Expose cached fixed geometry without retaining surface points."""

            statuses = list(scene_structural_statuses)
            labels = {str(item["label"]) for item in statuses}
            model = self._workspace_calibrator.model
            if model is not None:
                for object_id, label in (
                    ("countertop_calibration_1", "countertop"),
                    ("silver_sink_calibration_1", "silver sink"),
                ):
                    if label in labels:
                        continue
                    if label == "silver sink" and (
                        not self._workspace_calibrator.sink_enabled
                        or model.sink_min_z_m is None
                    ):
                        continue
                    statuses.append({
                        "object_id": object_id,
                        "label": label,
                        "role": "structural",
                        "receptacle_role": "none",
                        "fixed_identity": True,
                        "visual_color_rgb": list(object_color_rgb(object_id)),
                        "observed": True,
                        "geometry_updated": False,
                        "geometry_update_reason": "startup_calibrated_surface",
                        "existence_belief_source": "workspace_calibration",
                    })
            for status in statuses:
                geometry = self._fixed_structure_geometry_status.get(
                    str(status["object_id"]),
                    {"structural_voxel_count": 0, "world_aabb": None},
                )
                status.update(geometry)
            return tuple(statuses)

        def _hide_head_projected_points(
            self,
            points_world: np.ndarray,
            frame: RGBDFrame,
            head_screen_mask: np.ndarray | None,
        ) -> tuple[np.ndarray, int]:
            """Hide only the current camera's robot-head screen region."""

            points = np.asarray(points_world, dtype=np.float64)
            if head_screen_mask is None or not len(points):
                return np.arange(len(points), dtype=np.int64), 0
            mask = np.asarray(head_screen_mask, dtype=bool)
            if mask.shape != frame.depth_m.shape:
                raise ValueError("robot-head screen mask must match current depth")
            camera = (points - frame.pose.translation) @ frame.pose.rotation
            depth = camera[:, 2]
            visible = depth > 0.0
            rows = np.flatnonzero(visible)
            if not len(rows):
                return rows, 0
            u = np.rint(frame.intrinsics.fx * camera[rows, 0] / depth[rows] + frame.intrinsics.cx).astype(np.int64)
            v = np.rint(frame.intrinsics.fy * camera[rows, 1] / depth[rows] + frame.intrinsics.cy).astype(np.int64)
            inside = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
            hidden = np.zeros(len(points), dtype=bool)
            hidden[rows[inside]] = mask[v[inside], u[inside]]
            return np.flatnonzero(~hidden).astype(np.int64, copy=False), int(np.count_nonzero(hidden))

        def _publish_workspace_structures(
            self,
            stamp: Any,
        ) -> tuple[WorldAABB, ...]:
            """Cache fixed AABBs, publish one snapshot, then release samples."""

            if self._fixed_structure_aabbs is not None:
                return self._fixed_structure_aabbs
            if self._workspace_calibrator.model is None:
                return ()

            surfaces = self._workspace_calibrator.structural_surface_points(
                args.voxel_size_m
            )
            points, colors = [], []
            aabbs: list[WorldAABB] = []
            for label, surface_points in surfaces.items():
                if not len(surface_points):
                    continue
                is_countertop = label == workspace_config.countertop_label
                object_id = structural_object_id_by_label.get(
                    label,
                    "silver_sink_calibration_1" if label == "silver sink"
                    else "countertop_calibration_1" if label == "countertop"
                    else label.replace(" ", "_"),
                )
                final_geometry = finalize_world_geometry(
                    object_id,
                    label,
                    surface_points,
                    args.voxel_size_m,
                    workspace_model=self._workspace_calibrator.model,
                    coordinate_percentiles=(
                        workspace_config.structure_aabb_percentiles
                        if label in self._workspace_calibrator.fixed_structure_labels
                        else (0.0, 100.0)
                    ),
                    aabb_xy_margin_m=(
                        workspace_config.countertop_xy_margin_m
                        if is_countertop else 0.0
                    ),
                    # Each structure owns its measured extent. The countertop
                    # footprint is not a workspace boundary for shelves/fridges.
                    intersect_aabb_with_countertop_xy=False,
                    exclude_sink_from_countertop_aabb=(
                        is_countertop
                    ),
                    apply_workspace_point_filter=False,
                    clip_points_to_final_aabb=True,
                )
                surface_points = final_geometry.points_world
                aabb = lower_bbox_top(
                    final_geometry.aabb, self._workspace_calibrator.bbox_top_height(label)
                )
                if aabb is not None:
                    aabbs.append(aabb)
                self._fixed_structure_geometry_status[object_id] = {
                    "bbox_top_calibration": self._workspace_calibrator.bbox_top_status(label),
                    "bbox_top_original_z_max": (
                        None if final_geometry.aabb is None else float(final_geometry.aabb.max_xyz[2])
                    ),
                    "bbox_top_applied": aabb is not final_geometry.aabb,
                    "structural_voxel_count": int(len(surface_points)),
                    "aabb_clipped_voxel_count": int(
                        final_geometry.aabb_clipped_count
                    ),
                    "unconstrained_world_aabb": (
                        None if final_geometry.unconstrained_aabb is None else {
                            "min_xyz": final_geometry.unconstrained_aabb.min_xyz.tolist(),
                            "max_xyz": final_geometry.unconstrained_aabb.max_xyz.tolist(),
                            "source_voxel_count": (
                                final_geometry.unconstrained_aabb.source_voxel_count
                            ),
                        }
                    ),
                    "world_aabb": None if aabb is None else {
                        "min_xyz": aabb.min_xyz.tolist(),
                        "max_xyz": aabb.max_xyz.tolist(),
                        "source_voxel_count": aabb.source_voxel_count,
                    },
                }
                if not len(surface_points):
                    continue
                points.append(surface_points)
                # Structure topic and scene-graph card must use exactly the
                # same stable object-ID colour, so a stray structural surface
                # can be identified visually without guessing its label.
                color = np.asarray(object_color_rgb(object_id), dtype=np.uint8)
                colors.append(np.broadcast_to(color, surface_points.shape).copy())
            joined_points = np.concatenate(points) if points else np.empty((0, 3), dtype=np.float64)
            joined_colors = np.concatenate(colors) if colors else np.empty((0, 3), dtype=np.uint8)
            self._structure_publisher.publish(create_colored_pointcloud2(
                joined_points, joined_colors, frame_id=args.fixed_frame, stamp=stamp
            ))
            self._fixed_structure_aabbs = tuple(aabbs)
            self._workspace_calibrator.release_surface_points()
            return self._fixed_structure_aabbs

        def _filter_head_occluded_object_voxels(
            self,
            points_world: np.ndarray,
            frame: RGBDFrame,
            head_screen_mask: np.ndarray | None,
        ) -> tuple[np.ndarray, int]:
            """Apply only the view-dependent head gate after geometry locks."""

            points = np.asarray(points_world, dtype=np.float64)
            visible, head_hidden = self._hide_head_projected_points(
                points, frame, head_screen_mask
            )
            return points[visible], head_hidden

        def _publish_calibrating_status(
            self,
            *,
            detector_box_threshold: float | None,
            rgb_message: Any,
            rgb: np.ndarray,
            review_image_path: str | None,
            robot_head_excluded_depth_pixels: int,
            robot_body_geometry_excluded_pixels: int,
            model_rgb_exclusion: np.ndarray | None,
            pipeline_diagnostics: dict[str, float | int | None],
            timings_ms: dict[str, float],
            started: float,
        ) -> None:
            """Publish an explicit no-mapping status until startup geometry locks."""

            self._rgb_publisher.publish(create_rgb8_image(
                rgb, frame_id=str(rgb_message.header.frame_id or args.camera_frame),
                stamp=rgb_message.header.stamp,
            ))
            if self._debug_images_enabled:
                self._foreground_overlay_publisher.publish(create_rgb8_image(
                    rgb, frame_id=str(rgb_message.header.frame_id or args.camera_frame),
                    stamp=rgb_message.header.stamp,
                ))
            empty_points = np.empty((0, 3), dtype=np.float64)
            empty_colors = np.empty((0, 3), dtype=np.uint8)
            for publisher in (self._object_publisher, self._camera_layer_publisher):
                publisher.publish(create_colored_pointcloud2(
                    empty_points, empty_colors, frame_id=args.fixed_frame,
                    stamp=rgb_message.header.stamp,
                ))
            structural_aabbs = self._publish_workspace_structures(
                rgb_message.header.stamp
            )
            scene_graph, relation_diagnostics = build_spatial_relation_status(
                structural_aabbs, spatial_relation_config,
                receptacle_capabilities=relation_capabilities,
            )
            self._aabb_publisher.publish(create_aabb_marker_array(
                structural_aabbs,
                frame_id=args.fixed_frame,
                stamp=rgb_message.header.stamp,
            ))
            payload = {
                "frame_index": self._frame_index,
                "mapping_session_id": mapping_session_id,
                "scene_config_sha256": scene_config_sha256,
                "perception_config_verified": True,
                "perception_phase": self._perception_phase,
                "perception_vocabulary": list(self._perception.vocabulary or ()),
                "objects": [],
                "structures": self._structural_statuses(),
                "scene_graph": scene_graph,
                "scene_graph_diagnostics": relation_diagnostics,
                "timestamp_s": _stamp_seconds(rgb_message),
                "frame_stamp_ns": (
                    int(rgb_message.header.stamp.sec) * 1_000_000_000
                    + int(rgb_message.header.stamp.nanosec)
                ),
                "review_rgb_jpeg": review_image_path,
                "input": "startup_calibration",
                "startup_observation_buffer": self._startup_observation_buffer.status(),
                "startup_rgbd_buffer": self._startup_rgbd_buffer.status(),
                "detection_thresholds": {
                    "detector_box_threshold": detector_box_threshold,
                    "registration_new_object_score": registration_config.minimum_new_object_score,
                },
                "workspace_calibration": self._workspace_status(),
                "robot_head_exclusion": {
                    "enabled": robot_head_config.enabled,
                    "ready": self._robot_head_exclusion.ready,
                    "calibration_complete": self._robot_head_exclusion.calibration_complete,
                    "masked_depth_pixels": robot_head_excluded_depth_pixels,
                    "model_rgb_masked_pixels": 0 if model_rgb_exclusion is None else int(np.count_nonzero(model_rgb_exclusion)),
                    "model_rgb_boundary_row": self._robot_head_exclusion.model_rgb_boundary_row(),
                    "debug_jpeg": self._robot_head_debug_jpeg,
                },
                "robot_body_occlusion": {
                    "enabled": robot_body_config.enabled,
                    "body_links": list(self._robot_body_occlusion.link_names),
                    "geometry_excluded_pixels": robot_body_geometry_excluded_pixels,
                },
                "pipeline": pipeline_diagnostics,
                "debug_images_enabled": self._debug_images_enabled,
                "debug_capture": dict(self._debug_capture_frame),
                "timings_ms": timings_ms,
                "processing_ms": (perf_counter() - started) * 1000.0,
            }
            status_io_started = perf_counter()
            self._add_readiness(payload)
            self._status_log.write(payload, detailed=self._debug_images_enabled or args.full_status_log)
            self._previous_status_io_ms = (perf_counter() - status_io_started) * 1e3
            self._publish_status(payload)
            workspace_status = payload["workspace_calibration"]
            diagnostics = workspace_status.get("last_frame_diagnostics", {})
            targets = diagnostics.get("targets", {}) if isinstance(diagnostics, dict) else {}
            countertop_diagnostic = (
                targets.get(workspace_config.countertop_label, {})
                if isinstance(targets, dict) else {}
            )
            score = countertop_diagnostic.get("detector_score")
            score_text = "--" if score is None else f"{float(score):.2f}"
            sink_status = (
                f"{self._workspace_calibrator.sink_observation_count}/"
                f"{workspace_config.sink_min_frames}"
                if self._workspace_calibrator.sink_enabled else "disabled"
            )
            finalize_error = workspace_status.get("last_finalize_error")
            finalize_status = (
                "" if finalize_error is None
                else f" finalize_error={finalize_error}"
            )
            self.get_logger().info(
                "CALIBRATING "
                f"countertop={self._workspace_calibrator.countertop_observation_count}/"
                f"{workspace_config.warmup_frames}"
                f"[{countertop_diagnostic.get('reason', 'not_evaluated')},"
                f"score={score_text},depth="
                f"{countertop_diagnostic.get('valid_depth_points', 0)}/"
                f"{countertop_diagnostic.get('minimum_valid_depth_points', 0)}] "
                f"sink={sink_status} "
                f"robot_head_complete={self._robot_head_exclusion.calibration_complete}"
                f"{finalize_status}"
            )

        def _add_readiness(self, payload):
            calibration = self._object_reference
            object_status = calibration.status() if calibration is not None else {"enabled": False, "state": "OFF"}
            payload["object_calibration"] = object_status
            payload["object_absence_policy"] = ({
                **calibration.depth_config.to_dict(),
                "model": calibration.model,
                "update_policy": calibration.policy,
                "parameters": object_status.get("parameters"),
                "object_calibration": False,
                "confirmed_association_reset_log_odds": calibration.policy["initial_log_odds"],
                "confirmed_association_requires_geometry_update": True,
                "held_existence_update": "hold",
            })
            payload["task_readiness"] = {"required": calibration is not None,
                "ready": self._workspace_ready() and (calibration is None or calibration.ready),
                "mapping_session_id": mapping_session_id,
                "reason": object_status.get("reason", "물체 보정 옵션 꺼짐")}

        def _publish_status(self, payload):
            with self._readiness_publish_lock:
                self._add_readiness(payload)
                self._last_readiness_payload = dict(payload)
                self._status_publisher.publish(String(data=json.dumps(payload)))

        def _publish_readiness_progress(self):
            # Parameter estimation may finish while rosbag playback is paused.
            # Publish only changed progress; preserve the source timestamp and
            # serialize against normal publications so an old graph cannot win.
            with self._readiness_publish_lock:
                previous = self._last_readiness_payload
                if previous is None:
                    return
                payload = dict(previous)
                self._add_readiness(payload)
                if (payload["object_calibration"] != previous["object_calibration"]
                        or payload["task_readiness"] != previous["task_readiness"]):
                    self._last_readiness_payload = payload
                    self._status_publisher.publish(String(data=json.dumps(payload)))

        def _workspace_status(self) -> dict[str, object]:
            status = self._workspace_calibrator.status()
            status["debug_jpeg"] = self._workspace_debug_jpeg
            return status

        def _write_workspace_debug_overlay(
            self, image_bgr: np.ndarray, masks_by_label: dict[str, np.ndarray]
        ) -> str:
            """Persist the exact startup masks used to lock the workspace."""

            output = np.asarray(image_bgr).copy()
            colors = {
                workspace_config.countertop_label: (0, 200, 255),
            }
            if self._workspace_calibrator.sink_enabled:
                colors[workspace_config.sink_label] = (255, 255, 0)
            for label, mask in masks_by_label.items():
                contours, _ = cv2.findContours(
                    np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(output, contours, -1, colors.get(label, (210, 80, 210)), 2)
            status = self._workspace_calibrator.status()
            sink_status = (
                f"{status['sink_observation_count']}/{workspace_config.sink_min_frames}"
                if self._workspace_calibrator.sink_enabled else "disabled"
            )
            cv2.putText(
                output,
                f"{status['state']} countertop={status['countertop_observation_count']}/{workspace_config.warmup_frames} sink={sink_status}",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                cv2.LINE_AA,
            )
            diagnostics = status.get("last_frame_diagnostics", {})
            targets = diagnostics.get("targets", {}) if isinstance(diagnostics, dict) else {}
            calibration_labels = [workspace_config.countertop_label]
            if self._workspace_calibrator.sink_enabled:
                calibration_labels.append(workspace_config.sink_label)
            for row, label in enumerate(calibration_labels, start=1):
                item = targets.get(label, {}) if isinstance(targets, dict) else {}
                reason = str(item.get("reason", "not_evaluated"))
                score = item.get("detector_score")
                score_text = "--" if score is None else f"{float(score):.2f}"
                detail = (
                    f"{label}: {reason}; score={score_text}; "
                    f"depth={item.get('valid_depth_points', 0)}/"
                    f"{item.get('minimum_valid_depth_points', 0)}"
                )
                color = (90, 255, 90) if reason == "accepted" else (40, 40, 255)
                cv2.putText(
                    output, detail, (8, 24 + 23 * row),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA,
                )
            encoded, jpeg = cv2.imencode(
                ".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            if not encoded:
                raise RuntimeError("failed to encode workspace calibration overlay")
            return self._status_log.write_workspace_debug_jpeg(
                self._frame_index, bytes(jpeg)
            )

        def _feature_query_masks(self, frame: RGBDFrame) -> dict[str, np.ndarray]:
            """Project saved active local voxels to expected object masks.

            The model server uses each mask to crop an object-centred RGB
            region, then batches all such crops into one DINO forward pass.
            """

            queries: dict[str, np.ndarray] = {}
            for object_id, item in self._objects.items():
                if item.retired:
                    continue
                snapshot = item.submap.snapshot()
                if snapshot.voxel_count == 0:
                    continue
                projection = project_old_map_to_depth(
                    snapshot.points_world(item.pose()),
                    frame.depth_m,
                    frame.intrinsics,
                    frame.pose,
                )
                pixels = projection.pixels_uv
                in_view = pixels[:, 0] >= 0
                if not np.any(in_view):
                    continue
                mask = np.zeros(frame.depth_m.shape, dtype=np.bool_)
                visible_pixels = pixels[in_view]
                mask[visible_pixels[:, 1], visible_pixels[:, 0]] = True
                queries[object_id] = mask
            return queries

        def _write_projection_debug_overlay(self, bgr: np.ndarray, frame: RGBDFrame) -> str:
            """Persist where every current local map queried the depth image."""

            overlay = np.asarray(bgr).copy()
            for object_id, item in self._objects.items():
                if item.retired:
                    continue
                snapshot = item.submap.snapshot()
                if snapshot.voxel_count == 0:
                    continue
                residual = project_old_map_to_depth(
                    snapshot.points_world(item.pose()), frame.depth_m,
                    frame.intrinsics, frame.pose,
                )
                overlay = draw_projected_depth_overlay(
                    overlay,
                    label=item.label,
                    color_rgb=object_color_rgb(object_id),
                    pixels_uv=residual.pixels_uv,
                    projected_depth_m=residual.projected_depth_m,
                    measured_depth_m=residual.measured_depth_m,
                    residual_m=residual.residual_m,
                )
            review = overlay
            if overlay.shape[1] > 640:
                scale = 640.0 / float(overlay.shape[1])
                review = cv2.resize(
                    overlay, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            encoded, jpeg = cv2.imencode(".jpg", review, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not encoded:
                raise RuntimeError("failed to encode projected-depth debug overlay")
            return self._status_log.write_projection_debug_jpeg(
                self._frame_index, bytes(jpeg)
            )

        @staticmethod
        def _expected_depth_image(snapshot: Any, transform: np.ndarray, frame: RGBDFrame) -> np.ndarray:
            expected = np.full(frame.depth_m.shape, np.inf, dtype=np.float32)
            if snapshot.voxel_count == 0:
                return np.full(frame.depth_m.shape, np.nan, dtype=np.float32)
            projection = project_old_map_to_depth(
                snapshot.points_world(transform), frame.depth_m,
                frame.intrinsics, frame.pose, patch_radius_px=0,
            )
            valid = (
                (projection.pixels_uv[:, 0] >= 0)
                & np.isfinite(projection.projected_depth_m)
                & (projection.projected_depth_m > 0.0)
            )
            if np.any(valid):
                pixels = projection.pixels_uv[valid]
                np.minimum.at(
                    expected, (pixels[:, 1], pixels[:, 0]),
                    projection.projected_depth_m[valid],
                )
            expected[~np.isfinite(expected)] = np.nan
            return expected

        def _replace_lifted_mask(
            self,
            track_id: int,
            record: tuple[Any, Any, np.ndarray, float, float | None],
            mask: np.ndarray,
            frame: RGBDFrame,
        ) -> tuple[Any, Any, np.ndarray, float, float | None]:
            """Re-lift one observation after a geometry-only mask change."""

            observation = replace(record[0], mask=np.asarray(mask, dtype=bool))
            valid = (
                observation.mask & np.isfinite(frame.depth_m)
                & (frame.depth_m >= 0.10) & (frame.depth_m <= 5.0)
            )
            cloud = None
            if np.any(valid):
                try:
                    cloud = lift_instance_to_world(
                        frame,
                        InstanceMask(
                            Detection2D(
                                observation.box_xyxy,
                                observation.label,
                                observation.detector_score,
                            ),
                            observation.mask,
                        ),
                    )
                    cloud = self._filter_workspace_cloud(cloud, track_id)
                except InsufficientDepthError:
                    pass
            return (
                observation,
                cloud,
                valid,
                float(np.count_nonzero(valid) / max(1, np.count_nonzero(observation.mask))),
                float(np.median(frame.depth_m[valid])) if np.any(valid) else None,
            )

        def _exclude_receptacle_foreground_masks(
            self,
            matched: dict[int, str],
            lifted: dict[int, tuple[Any, Any, np.ndarray, float, float | None]],
            frame: RGBDFrame,
        ) -> dict[int, tuple[Any, Any, np.ndarray, float, float | None]]:
            """Map only the base surface of a configured support/container."""

            raw_masks = {
                str(track_id): record[0].mask for track_id, record in lifted.items()
            }
            roles = {
                str(track_id): receptacle_role_by_label.get(record[0].label, "none")
                for track_id, record in lifted.items()
            }
            result = exclude_receptacle_foreground_masks(
                raw_masks,
                roles,
                foreground_margin_px=args.receptacle_foreground_margin_px,
            )
            resolved = dict(lifted)
            self._mask_audit_by_object_id = {}
            self._receptacle_overlay_masks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for track_id, object_id in matched.items():
                record = lifted.get(track_id)
                if record is None:
                    continue
                raw_count = int(np.count_nonzero(record[0].mask))
                excluded = int(result.foreground_excluded_pixels_by_key[str(track_id)])
                geometry_mask = result.masks_by_key[str(track_id)]
                foreign_mask = result.foreign_masks_by_key[str(track_id)] & record[0].mask
                dilated_foreground = (
                    result.dilated_foreground_masks_by_key[str(track_id)]
                    & record[0].mask
                )
                margin_mask = dilated_foreground & ~foreign_mask
                self._receptacle_overlay_masks[track_id] = (
                    geometry_mask, foreign_mask, margin_mask
                )
                # `lifted` was built from this very frame with the same depth
                # and workspace filters. Reuse successful, unchanged geometry
                # only here (never cache it across frames). Keep the old path
                # for unavailable clouds, including its depth-summary handling.
                if record[1] is None or not np.array_equal(record[0].mask, geometry_mask):
                    resolved[track_id] = self._replace_lifted_mask(
                        track_id, record, geometry_mask, frame
                    )
                self._mask_audit_by_object_id[object_id] = {
                    "raw_mask_pixels": raw_count,
                    "foreground_excluded_pixels": excluded,
                    "foreign_object_mask_pixels": int(np.count_nonzero(foreign_mask)),
                    "foreign_object_margin_pixels": int(np.count_nonzero(margin_mask)),
                    "final_geometry_mask_pixels": int(np.count_nonzero(geometry_mask)),
                }
            return resolved

        def _resolve_geometry_mask_ownership(
            self,
            matched: dict[int, str],
            lifted: dict[int, tuple[Any, Any, np.ndarray, float, float | None]],
            frame: RGBDFrame,
            *,
            motion_evidence_by_object_id: dict[str, float] | None = None,
        ) -> tuple[
            dict[int, tuple[Any, Any, np.ndarray, float, float | None]],
            dict[str, Any],
            dict[int, np.ndarray],
        ]:
            """Return raw geometry masks plus continuous shared-pixel support."""
            pairs = {
                object_id: (track_id, lifted[track_id][0])
                for track_id, object_id in matched.items() if track_id in lifted
            }
            default_support = {
                track_id: observation.mask.astype(np.float32)
                for _, (track_id, observation) in pairs.items()
            }
            if len(pairs) < 2:
                return lifted, {"overlap_pixels": 0, "assigned_pixels": 0, "unassigned_pixels": 0}, default_support
            masks = {object_id: observation.mask for object_id, (_, observation) in pairs.items()}
            if not np.any(np.sum(np.stack(tuple(masks.values())), axis=0) > 1):
                return lifted, {"overlap_pixels": 0, "assigned_pixels": 0, "unassigned_pixels": 0}, default_support
            expected = {
                object_id: self._expected_depth_image(item.submap.snapshot(), item.pose(), frame)
                if (item := self._objects.get(object_id)) is not None
                else np.full(frame.depth_m.shape, np.nan, dtype=np.float32)
                for object_id in pairs
            }
            ownership = resolve_mask_ownership(
                masks,
                expected,
                frame.depth_m,
                depth_standard_deviation_m=0.03,
                receptacle_role_by_object_id={
                    object_id: receptacle_role_by_label.get(
                        observation.label, "none"
                    )
                    for object_id, (_, observation) in pairs.items()
                },
                motion_evidence_by_object_id=motion_evidence_by_object_id,
            )
            support_by_track_id: dict[int, np.ndarray] = {}
            for object_id, (track_id, observation) in pairs.items():
                support = ownership.responsibilities_by_object_id[object_id]
                support_by_track_id[track_id] = support
                audit = self._mask_audit_by_object_id.setdefault(object_id, {})
                mask_pixels = int(np.count_nonzero(observation.mask))
                audit["geometry_responsibility_support"] = (
                    float(np.sum(support[observation.mask]) / mask_pixels)
                    if mask_pixels else 0.0
                )
            return lifted, {
                "overlap_pixels": ownership.overlap_pixels,
                "assigned_pixels": ownership.assigned_pixels,
                "unassigned_pixels": ownership.unassigned_pixels,
                "ambiguous_object_ids": list(ownership.ambiguous_object_ids),
            }, support_by_track_id

        def _write_lifting_debug_board(
            self,
            bgr: np.ndarray,
            frame: RGBDFrame,
            item: LiveObjectGeometry,
            observation: Any,
            valid_depth_mask: np.ndarray,
            detector_mask: np.ndarray | None = None,
        ) -> str:
            """Persist the exact input/output stages for one observed object."""

            snapshot = item.submap.snapshot()
            active_pixels = np.empty((0, 2), dtype=np.int32)
            if snapshot.voxel_count:
                projection = project_old_map_to_depth(
                    snapshot.points_world(item.pose()), frame.depth_m,
                    frame.intrinsics, frame.pose,
                )
                active_pixels = projection.pixels_uv[projection.pixels_uv[:, 0] >= 0]
            board = draw_lifting_pipeline_board(
                bgr,
                object_id=item.object_id,
                label=item.label,
                raw_mask=observation.mask if detector_mask is None else detector_mask,
                valid_depth_mask=valid_depth_mask,
                active_voxel_pixels_uv=active_pixels,
                counts={
                    "mask_pixels": item.last_mask_pixels,
                    "valid_depth_pixels": item.last_valid_depth_pixels,
                    "lifted_points": item.lifted_point_count or 0,
                    "integrated_voxels": item.integrated_voxel_count or 0,
                    "allocated_voxels": item.allocated_voxel_count or 0,
                    "active_voxels": item.submap.active_voxel_count,
                },
                object_color_rgb=object_color_rgb(item.object_id),
            )
            encoded, jpeg = cv2.imencode(".jpg", board, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not encoded:
                raise RuntimeError("failed to encode lifting debug board")
            return self._status_log.write_lifting_debug_jpeg(
                item.object_id, self._frame_index, bytes(jpeg)
            )

        @staticmethod
        def _store_depth_diagnostics(
            item: LiveObjectGeometry, visibility: Any
        ) -> None:
            item.visibility_probability = visibility.visibility_probability
            item.field_of_view_fraction = visibility.field_of_view_fraction
            item.valid_depth_fraction = visibility.valid_depth_fraction
            item.mean_empty_probability = visibility.mean_empty_probability
            item.occlusion_probability = visibility.mean_occluded_probability
            item.geometry_support_probability = 1.0 - visibility.mean_occluded_probability
            item.surface_probability = float(np.clip(
                visibility.field_of_view_fraction
                * visibility.valid_depth_fraction
                * visibility.mean_surface_probability,
                0.0, 1.0,
            ))
            item.depth_projected_median_m = visibility.projected_depth_median_m
            item.depth_measured_median_m = visibility.measured_depth_median_m
            item.depth_residual_median_m = visibility.residual_depth_median_m
            item.depth_residual_p10_m = visibility.residual_depth_p10_m
            item.depth_residual_p90_m = visibility.residual_depth_p90_m

        def _run(self) -> None:
            while not self._stop.is_set():
                try:
                    prefetched = None
                    if self._perception_lookahead.pending:
                        prepared = self._perception_lookahead.take()
                        if prepared is None or self._stop.is_set():
                            continue
                        (rgb_message, depth_message, enqueued_at_s), prefetched = prepared
                    else:
                        rgb_message, depth_message, enqueued_at_s = self._queue.get(timeout_s=0.1)
                    self._process(rgb_message, depth_message, enqueued_at_s, prefetched=prefetched)
                except Empty:
                    continue
                except Exception as error:
                    if not self._stop.is_set() and rclpy.ok():
                        text = str(error)
                        if "Connection refused" in text:
                            # The sensor may start before the resident GPU models.
                            # Keep the latest RGB-D frame and avoid flooding one
                            # identical, actionable startup warning at camera rate.
                            if monotonic() - self._last_perception_error_s >= 5.0:
                                self.get_logger().warning(
                                    "live model server is unavailable at "
                                    f"{args.perception_host}:{args.perception_port}; "
                                    "start scripts/start_perception_servers.sh "
                                    "<scene-config.json>"
                                )
                                self._last_perception_error_s = monotonic()
                        else:
                            self.get_logger().error(
                                f"live RGB-D processing failed: {error}"
                            )

        def _prefetch_perception(self, camera_info, exclusion):
            # This worker owns no map, pose, reference, holding or frame-index
            # state. It only reads an immutable input pair and camera settings.
            while not self._stop.is_set():
                try:
                    pair = self._queue.get(timeout_s=.1)
                    break
                except Empty:
                    continue
            else:
                return None
            rgb_message = pair[0]
            started = perf_counter()
            bgr = cv2.imdecode(np.frombuffer(bytes(rgb_message.data), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("unreadable compressed RGB message")
            bgr, intrinsics = RGBRectifier(args.rgb_input_geometry).prepare(bgr, camera_info)
            decode_ms = (perf_counter() - started) * 1e3
            model_bgr = bgr.copy() if exclusion is not None else bgr
            if exclusion is not None:
                model_bgr[exclusion] = 0
            frame_key = f"{rgb_message.header.stamp.sec}.{rgb_message.header.stamp.nanosec:09d}"
            started = perf_counter()
            # Legacy query_features are unused by this runtime. Paired DINO
            # mask evidence is requested on the mapping owner for this exact
            # frame after its detections arrive, with current frozen references.
            result = self._perception.infer(model_bgr, frame_key=frame_key, feature_query_masks={})
            return pair, (bgr, intrinsics, decode_ms, result, (perf_counter() - started) * 1e3)

        def _process(
            self,
            rgb_message: Any,
            depth_message: Any,
            enqueued_at_s: float,
            *, prefetched=None,
        ) -> None:
            if self._camera_info is None or self._camera_pose is None:
                return
            self._debug_capture_frame = self._debug_capture.begin_frame()
            self._debug_images_enabled = self._debug_capture_frame["enabled"]
            worker_started_s = monotonic()
            pipeline_diagnostics = self._pipeline_diagnostics(
                rgb_message,
                depth_message,
                enqueued_at_s=enqueued_at_s,
                worker_started_s=worker_started_s,
            )
            started = perf_counter()
            stage_started = perf_counter()
            if prefetched is None:
                encoded = np.frombuffer(bytes(rgb_message.data), dtype=np.uint8)
                bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("unreadable compressed RGB message")
                bgr, intrinsics = self._rgb_rectifier.prepare(bgr, self._camera_info)
                rgb_decode_ms = (perf_counter() - stage_started) * 1e3
            else:
                bgr, intrinsics, rgb_decode_ms = prefetched[:3]
            pipeline_diagnostics["perception_prefetched"] = prefetched is not None
            stage_started = perf_counter()
            rgb = bgr_to_rgb8(bgr)
            review_image_path = None
            if self._debug_images_enabled:
                review_bgr = bgr
                if bgr.shape[1] > 640:
                    scale = 640.0 / float(bgr.shape[1])
                    review_bgr = cv2.resize(
                        bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                encoded_review, review_jpeg = cv2.imencode(
                    ".jpg", review_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                if not encoded_review:
                    raise RuntimeError("failed to encode review RGB image")
                review_image_path = self._status_log.write_rgb_jpeg(
                    self._frame_index, bytes(review_jpeg)
                )
            depth = decode_oak_depth_16uc1(bytes(depth_message.data), width=depth_message.width, height=depth_message.height, step_bytes=depth_message.step, is_bigendian=bool(depth_message.is_bigendian))
            # The head is camera-fixed.  Learn it from untouched startup depth,
            # before the moving-arm URDF gate can split its near-depth region.
            robot_head_mask = self._robot_head_exclusion.update(depth, rgb)
            if robot_head_config.enabled and robot_head_mask is None:
                if (
                    self._robot_head_exclusion.failed
                    and not self._robot_head_failure_reported
                ):
                    self.get_logger().error(
                        "robot-head calibration failed; mapping is blocked. "
                        "Check the startup camera view and robot_head_exclusion.yaml."
                    )
                    self._robot_head_failure_reported = True
                self._publish_calibrating_status(
                    # Head calibration precedes the first perception request.
                    detector_box_threshold=None,
                    rgb_message=rgb_message,
                    rgb=rgb,
                    review_image_path=review_image_path,
                    robot_head_excluded_depth_pixels=0,
                    robot_body_geometry_excluded_pixels=0,
                    model_rgb_exclusion=None,
                    pipeline_diagnostics=pipeline_diagnostics,
                    timings_ms={
                        "rgb_decode_ms": rgb_decode_ms,
                        "frame_prepare_ms": (perf_counter() - stage_started) * 1e3,
                    },
                    started=started,
                )
                self._frame_index += 1
                return
            frame_stamp_ns = (
                int(rgb_message.header.stamp.sec) * 1_000_000_000
                + int(rgb_message.header.stamp.nanosec)
            )
            robot_body_result, gripper_raw_mask = self._robot_body_masks(
                depth, intrinsics, frame_stamp_ns
            )
            if robot_body_result is None:
                robot_raw_mask = np.zeros(depth.shape, dtype=bool)
                robot_body_mask = np.zeros(depth.shape, dtype=bool)
            else:
                robot_raw_mask = robot_body_result.raw_mask
                robot_body_mask = robot_body_result.effective_mask
            robot_body_geometry_excluded_pixels = int(
                np.count_nonzero(robot_body_mask & np.isfinite(depth))
            )
            model_rgb_exclusion = self._robot_head_exclusion.model_rgb_exclusion_mask()
            if (
                self._debug_images_enabled
                and robot_head_mask is not None
                and self._robot_head_debug_jpeg is None
            ):
                overlay = draw_robot_head_exclusion_overlay(
                    bgr,
                    head_mask=robot_head_mask,
                    model_rgb_exclusion=model_rgb_exclusion,
                    boundary_row=self._robot_head_exclusion.model_rgb_boundary_row(),
                )
                if overlay.shape[1] > 640:
                    scale = 640.0 / float(overlay.shape[1])
                    overlay = cv2.resize(overlay, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                encoded_overlay, overlay_jpeg = cv2.imencode(
                    ".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 90]
                )
                if not encoded_overlay:
                    raise RuntimeError("failed to encode robot-head debug image")
                self._robot_head_debug_jpeg = self._status_log.write_robot_head_debug_jpeg(
                    self._frame_index, bytes(overlay_jpeg)
                )
            robot_head_excluded_depth_pixels = 0
            if robot_head_mask is not None:
                robot_head_excluded_depth_pixels = int(
                    np.count_nonzero(robot_head_mask & np.isfinite(depth))
                )
                # Keep RGB/model inference intact; only prevent a camera-fixed
                # robot part from becoming an object's 3-D measurement.
                depth = depth.copy()
                depth[robot_head_mask] = np.nan
            if model_rgb_exclusion is not None:
                # The startup head boundary is a global input rule, not just
                # a detector crop: no RGB-D point below it may initialise or
                # update a structural/object map.
                depth = depth.copy()
                depth[model_rgb_exclusion] = np.nan
            frame = RGBDFrame(
                rgb=rgb,
                depth_m=depth,
                intrinsics=intrinsics,
                pose=self._camera_pose,
                timestamp_s=_stamp_seconds(rgb_message),
                frame_id=str(rgb_message.header.frame_id or args.camera_frame),
            )
            frame_prepare_ms = (perf_counter() - stage_started) * 1e3
            stage_started = perf_counter()
            feature_query_masks = ({} if self._perception_phase == "runtime_mapping"
                                   else self._feature_query_masks(frame))
            if model_rgb_exclusion is not None:
                feature_query_masks = {
                    object_id: mask & ~model_rgb_exclusion
                    for object_id, mask in feature_query_masks.items()
                }
            query_projection_ms = (perf_counter() - stage_started) * 1e3
            stage_started = perf_counter()
            frame_key = f"{rgb_message.header.stamp.sec}.{rgb_message.header.stamp.nanosec:09d}"
            model_bgr = bgr
            if model_rgb_exclusion is not None:
                model_bgr = bgr.copy()
                # A neutral black region contains no image evidence for
                # GroundingDINO, MASA, MobileSAM or DINOv3.
                model_bgr[model_rgb_exclusion] = 0
            perception = prefetched[3] if prefetched is not None else self._perception.infer(
                model_bgr,
                frame_key=frame_key,
                feature_query_masks=feature_query_masks,
                detector_box_threshold=(workspace_config.detector_box_threshold
                                        if self._perception_phase == "calibration" else None),
            )
            perception_round_trip_ms = prefetched[4] if prefetched is not None else (perf_counter() - stage_started) * 1e3
            person_mask_raw = np.asarray(perception.person_mask, dtype=bool)
            if person_mask_raw.shape != depth.shape:
                raise RuntimeError("person mask shape does not match synchronized RGB-D frame")
            person_mask = dilate_person_mask(
                person_mask_raw, foreground_occlusion_config.person_dilation_px
            )
            if model_rgb_exclusion is not None:
                person_mask &= ~model_rgb_exclusion
            foreground_mask = robot_body_mask | person_mask
            robot_margin = robot_body_mask & ~robot_raw_mask
            person_margin = person_mask & ~person_mask_raw
            foreground_overlap = robot_body_mask & person_mask
            foreground_overlay = None
            if self._debug_images_enabled:
                foreground_overlay = bgr.copy()
                foreground_overlay[robot_raw_mask] = (
                    0.45 * foreground_overlay[robot_raw_mask]
                    + 0.55 * np.asarray((0, 145, 255), dtype=np.float32)
                ).astype(np.uint8)
                foreground_overlay[robot_margin] = (
                    0.45 * foreground_overlay[robot_margin]
                    + 0.55 * np.asarray((50, 50, 255), dtype=np.float32)
                ).astype(np.uint8)
                foreground_overlay[person_mask_raw] = (
                    0.45 * foreground_overlay[person_mask_raw]
                    + 0.55 * np.asarray((255, 0, 255), dtype=np.float32)
                ).astype(np.uint8)
                foreground_overlay[person_margin] = (
                    0.55 * foreground_overlay[person_margin]
                    + 0.45 * np.asarray((255, 180, 255), dtype=np.float32)
                ).astype(np.uint8)
                foreground_overlay[foreground_overlap] = (
                    0.35 * foreground_overlay[foreground_overlap]
                    + 0.65 * np.asarray((0, 255, 255), dtype=np.float32)
                ).astype(np.uint8)
            observations = perception.observations
            if model_rgb_exclusion is not None:
                observations = tuple(
                    replace(observation, mask=observation.mask & ~model_rgb_exclusion)
                    for observation in observations
                    if np.any(observation.mask & ~model_rgb_exclusion)
                )
            calibration_labels = set(self._workspace_calibrator.calibration_labels)
            calibration_masks: dict[str, np.ndarray] = {}
            calibration_detector_scores: dict[str, float] = {}
            for observation in observations:
                if observation.label not in calibration_labels:
                    continue
                previous = calibration_masks.get(observation.label)
                if previous is None or np.count_nonzero(observation.mask) > np.count_nonzero(previous):
                    calibration_masks[observation.label] = observation.mask
                    calibration_detector_scores[observation.label] = float(
                        observation.detector_score
                    )
            workspace_was_ready = self._workspace_calibrator.ready
            if not workspace_was_ready and startup_buffer_config.enabled:
                # Copy only diagnostic observations. Do not register tracks,
                # integrate references or assume that these frames are normal.
                startup_exclusion = foreground_mask.copy()
                if model_rgb_exclusion is not None:
                    startup_exclusion |= model_rgb_exclusion
                try:
                    self._startup_observation_buffer.capture(
                        frame, observations, frame_index=self._frame_index,
                        exclusion_mask=startup_exclusion,
                        detector_box_threshold=perception.detector_box_threshold,
                    )
                except ValueError as error:
                    self.get_logger().warning(f"startup observation capture skipped: {error}")
            calibration_exclusion = movable_exclusion_mask(
                observations, set(movable_labels), depth.shape,
                registration_config.minimum_new_object_score,
                foreground_margin_px=args.receptacle_foreground_margin_px,
            ) if not workspace_was_ready else None
            if not workspace_was_ready and self._debug_images_enabled:
                # Exact inputs to startup lifting, including pixel correspondence.
                labels = sorted(calibration_masks)
                np.savez_compressed(
                    self._status_log.run_dir / "workspace_calibration"
                    / f"frame_{self._frame_index:06d}_inputs.npz",
                    rgb=frame.rgb,
                    depth_m=frame.depth_m,
                    valid_depth_mask=frame.valid_depth_mask,
                    labels=np.asarray(labels, dtype=str),
                    masks=(np.stack([calibration_masks[label] for label in labels])
                           if labels else np.empty((0, *depth.shape), dtype=bool)),
                    movable_exclusion_mask=calibration_exclusion,
                    foreground_margin_px=args.receptacle_foreground_margin_px,
                    intrinsics=np.asarray([
                        intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy
                    ]),
                    rotation=frame.pose.rotation,
                    translation=frame.pose.translation,
                    timestamp_s=frame.timestamp_s,
                )
            excluded = foreground_mask.copy()
            if model_rgb_exclusion is not None:
                excluded |= model_rgb_exclusion
            calibration = self._object_reference
            if not workspace_was_ready:
                calibration.collect_initial(observations, frame, excluded,
                    frame_index=self._frame_index)
            else:
                calibration.bind_registered(self._objects)
                # Query missing objects as well: detection is not required.
                calibration.process_frame(frame, excluded, frame_index=self._frame_index,
                    objects=self._objects, observations=observations)
            if (args.perception_lookahead and workspace_was_ready and calibration.ready
                    and not self._stop.is_set()):
                # Current-frame GPU evidence has finished. Overlap only the
                # next detection request with the remaining CPU mapping work.
                self._perception_lookahead.start(self._prefetch_perception,
                    self._camera_info, None if model_rgb_exclusion is None else model_rgb_exclusion.copy())
            self._workspace_calibrator.update(
                frame,
                calibration_masks,
                detector_scores_by_label=calibration_detector_scores,
                movable_exclusion_mask=calibration_exclusion,
            )
            if self._debug_images_enabled and (
                not workspace_was_ready or self._workspace_debug_jpeg is None
            ):
                self._workspace_debug_jpeg = self._write_workspace_debug_overlay(
                    bgr, calibration_masks
                )
            if not self._workspace_ready():
                calibration_timings = {
                    "rgb_decode_ms": rgb_decode_ms,
                    "frame_prepare_ms": frame_prepare_ms,
                    "query_projection_ms": query_projection_ms,
                    "perception_round_trip_ms": perception_round_trip_ms,
                    **perception.server_stage_timings_ms,
                }
                self._publish_calibrating_status(
                    detector_box_threshold=perception.detector_box_threshold,
                    rgb_message=rgb_message,
                    rgb=rgb,
                    review_image_path=review_image_path,
                    robot_head_excluded_depth_pixels=robot_head_excluded_depth_pixels,
                    robot_body_geometry_excluded_pixels=(
                        robot_body_geometry_excluded_pixels
                    ),
                    model_rgb_exclusion=model_rgb_exclusion,
                    pipeline_diagnostics=pipeline_diagnostics,
                    timings_ms=calibration_timings,
                    started=started,
                )
                self._frame_index += 1
                return
            if not workspace_was_ready:
                if self._object_reference is not None:
                    self._object_reference.start(
                        self._startup_observation_buffer.records(), self._bootstrap_rgbd_buffer,
                        workspace=self._workspace_calibrator.model,
                        depth_component_config=instance_depth_config, robot_body=self._robot_body_occlusion,
                        boundary_row=self._robot_head_exclusion.model_rgb_boundary_row(),
                        minimum_detector_score=registration_config.minimum_new_object_score,
                        receptacle_margin_px=args.receptacle_foreground_margin_px,
                    )
                # Seal by receipt time at READY, including inputs received while
                # the final structural frame was processed. No fixed time limit.
                self._startup_rgbd_buffer.finish(
                    self._status_log.run_dir / "startup_rgbd_inputs",
                    metadata={"mapping_session_id": mapping_session_id,
                              "scene_config_sha256": scene_config_sha256,
                              "workspace_ready_source_rgb_stamp_ns": frame_stamp_ns,
                              "workspace_model": self._workspace_calibrator.model.to_dict()
                                  if self._workspace_calibrator.model is not None else None,
                              "model_rgb_boundary_row": self._robot_head_exclusion.model_rgb_boundary_row(),
                              "object_observations_manifest": "../startup_observations/manifest.json",
                              "tf_max_age_ms": robot_body_config.max_tf_age_ms},
                )
                self._startup_observation_buffer.finish(
                    self._status_log.run_dir / "startup_observations",
                    metadata={
                        "mapping_session_id": mapping_session_id,
                        "scene_config_sha256": scene_config_sha256,
                        "fixed_frame": args.fixed_frame,
                        "camera_frame": frame.frame_id,
                        "workspace_ready_timestamp_s": frame.timestamp_s,
                        "workspace_model": self._workspace_calibrator.model.to_dict()
                            if self._workspace_calibrator.model is not None else None,
                        "registration_minimum_new_object_score": registration_config.minimum_new_object_score,
                        "threshold_note": "stored detections use the startup threshold; recheck runtime eligibility offline",
                    },
                )
                # Movable masks in this frame were exclusion-only, not registered.
                # Start fresh movable tracking on the next RGB-D frame, after
                # fixed workspace geometry is available to lifting and relations.
                self._perception.transition_vocabulary(scene.runtime_detection_labels)
                self._perception_phase = "runtime_mapping"
                self.get_logger().info(
                    "workspace READY: switching perception from structural "
                    "calibration prompts to movable runtime prompts"
                )
                self._publish_calibrating_status(
                    detector_box_threshold=perception.detector_box_threshold,
                    rgb_message=rgb_message,
                    rgb=rgb,
                    review_image_path=review_image_path,
                    robot_head_excluded_depth_pixels=robot_head_excluded_depth_pixels,
                    robot_body_geometry_excluded_pixels=(
                        robot_body_geometry_excluded_pixels
                    ),
                    model_rgb_exclusion=model_rgb_exclusion,
                    pipeline_diagnostics=pipeline_diagnostics,
                    timings_ms={
                        "rgb_decode_ms": rgb_decode_ms,
                        "frame_prepare_ms": frame_prepare_ms,
                        "query_projection_ms": query_projection_ms,
                        "perception_round_trip_ms": perception_round_trip_ms,
                        **perception.server_stage_timings_ms,
                    },
                    started=started,
                )
                self._frame_index += 1
                return
            if self._frame_index == 0 or not self._objects:
                model = self._workspace_calibrator.model
                self.get_logger().info(
                    "workspace READY: "
                    f"sink={'ready' if model is not None and model.sink_min_z_m is not None else 'unavailable'}"
                )
            stage_started = perf_counter()
            lifted: dict[int, tuple[Any, Any, np.ndarray, float, float | None]] = {}
            registration_observations = []
            depth_components_by_track_id: dict[int, Any] = {}
            detector_masks_by_track_id: dict[int, np.ndarray] = {}
            robot_body_overlap_by_track_id: dict[int, float] = {}
            human_overlap_by_track_id: dict[int, float] = {}
            geometry_unavailable_reason_by_track_id: dict[int, str] = {}
            for observation in observations:
                if observation.label not in movable_labels:
                    continue
                # This uses the original MobileSAM mask, before depth-component
                # selection removes arm pixels.  It therefore answers the
                # question "does the arm cover this object in the image?".
                robot_body_overlap_by_track_id[observation.track_id] = (
                    mask_overlap_ratio(observation.mask, robot_body_mask)
                )
                human_overlap_by_track_id[observation.track_id] = (
                    mask_overlap_ratio(observation.mask, person_mask)
                )
                # Keep robot/person depth for occlusion evidence, but remove
                # it before depth-layer selection so it cannot define this
                # object's 3-D pose, submap, or bounding box.
                geometry_candidate_mask = observation.mask & ~foreground_mask
                depth_component = select_instance_depth_component(
                    depth, geometry_candidate_mask, instance_depth_config
                )
                depth_components_by_track_id[observation.track_id] = depth_component
                detector_masks_by_track_id[observation.track_id] = observation.mask
                geometry_observation = replace(
                    observation, mask=depth_component.mask
                )
                mask_pixels = int(np.count_nonzero(geometry_observation.mask))
                valid_depth = geometry_observation.mask & np.isfinite(depth) & (depth >= 0.10) & (depth <= 5.0)
                quality = float(np.count_nonzero(valid_depth) / max(1, mask_pixels))
                cloud = None
                position = None
                median_depth = None
                liftable_instance = geometry_instance_mask_or_none(
                    geometry_observation.box_xyxy,
                    geometry_observation.label,
                    geometry_observation.detector_score,
                    geometry_observation.mask,
                )
                if liftable_instance is None:
                    geometry_input_pixels = int(
                        np.count_nonzero(geometry_candidate_mask)
                    )
                    geometry_unavailable_reason_by_track_id[observation.track_id] = (
                        "foreground_fully_occluded"
                        if not geometry_input_pixels
                        else "no_valid_geometry_depth"
                    )
                else:
                    try:
                        cloud = lift_instance_to_world(frame, liftable_instance)
                        cloud = self._filter_workspace_cloud(
                            cloud, geometry_observation.track_id
                        )
                        if cloud is not None and len(cloud.points_world):
                            position = np.median(cloud.points_world, axis=0)
                            median_depth = (
                                float(np.median(depth[valid_depth]))
                                if np.any(valid_depth) else None
                            )
                    except InsufficientDepthError:
                        pass
                lifted[observation.track_id] = (geometry_observation, cloud, valid_depth, quality, median_depth)
                registration_observations.append(MovableObjectObservation(
                    track_id=observation.track_id,
                    label=observation.label,
                    position_world_m=position,
                    bbox_xyxy=observation.box_xyxy,
                    detection_confidence=observation.detector_score,
                    tracking_confidence=observation.tracking_score,
                    depth_quality=quality,
                    dino_feature=observation.dino_feature,
                    median_depth_m=median_depth,
                ))
            existence_prior_by_object_id = {
                object_id: registrar.registered_object(object_id)
                for object_id in self._objects
            }
            update = registrar.update(
                frame_index=self._frame_index, timestamp_s=frame.timestamp_s,
                observations=registration_observations,
            )
            # Remove retired maps before ownership, motion, holding or depth
            # visibility can use them. The same ID then takes the new-map path.
            archive_reactivated_geometry(
                self._objects, self._archived_geometry, update.reactivated_object_ids,
            )
            if self._object_reference is not None:
                for object_id in update.reactivated_object_ids:
                    self._object_reference.reset_runtime_reference(object_id)
            lift_and_registration_ms = (perf_counter() - stage_started) * 1e3
            stage_started = perf_counter()
            geometry_stage_started = stage_started
            preprocess_timings = {}
            preprocess_started = perf_counter()
            matched = dict(update.geometry_matches)
            geometry_reasons = {
                track_id: "direct_track"
                for track_id, _ in update.direct_matches
            }
            geometry_reasons.update({
                track_id: "confirmed_reassociation"
                for track_id, _ in update.confirmed_reassociations
            })
            geometry_reasons.update({
                track_id: "confirmed_reactivation"
                for track_id, object_id in update.confirmed_reassociations
                if object_id in update.reactivated_object_ids
            })
            for promoted in update.promotions:
                matched[promoted.track_id] = promoted.object_id
                geometry_reasons[promoted.track_id] = "new_registration"
            registration_observation_by_track_id = {
                observation.track_id: observation
                for observation in registration_observations
            }
            detection_existence_evidence_by_object_id = {} if object_depth_config is not None else {
                object_id: registrar.observation_log_odds_evidence(
                    registration_observation_by_track_id[track_id]
                )
                for track_id, object_id in matched.items()
                if track_id in registration_observation_by_track_id
            }
            matched_track_by_object_id = {
                object_id: track_id for track_id, object_id in matched.items()
            }
            ownership_motion_by_object_id: dict[str, float] = {}
            projected_overlap_by_object_id: dict[str, float] = {}
            raw_projected_overlap_by_object_id: dict[str, float] = {}
            temporal_mask_overlap_by_object_id: dict[str, float] = {}
            temporal_bbox_overlap_by_object_id: dict[str, float] = {}
            temporal_2d_overlap_by_object_id: dict[str, float] = {}
            motion_displacement_by_object_id: dict[str, float] = {}
            motion_identity_continuity_by_object_id: dict[str, float] = {}
            for track_id, object_id in matched.items():
                if geometry_reasons.get(track_id) != "direct_track":
                    continue
                item = self._objects.get(object_id)
                record = lifted.get(track_id)
                old_projection = feature_query_masks.get(object_id)
                if (
                    item is None
                    or record is None
                    or record[0].dino_feature is None
                    or not len(item.submap.snapshot().voxel_indices_object)
                ):
                    continue
                registered = registrar.registered_object(object_id)
                if registered.dino_prototype is None:
                    continue
                observed_mask = detector_masks_by_track_id.get(track_id, record[0].mask)
                if old_projection is not None:
                    raw_projected_overlap_by_object_id[object_id] = projected_mask_overlap(
                        observed_mask, old_projection
                    )
                    projected_overlap = projected_mask_overlap(
                        observed_mask & ~foreground_mask,
                        old_projection & ~foreground_mask,
                    )
                    projected_overlap_by_object_id[object_id] = projected_overlap
                temporal_mask_overlap = (
                    0.0 if item.last_raw_detector_mask is None
                    else projected_mask_overlap(observed_mask, item.last_raw_detector_mask)
                )
                temporal_bbox_overlap = (
                    0.0 if item.last_raw_detector_box_xyxy is None
                    else bbox_iou(record[0].box_xyxy, item.last_raw_detector_box_xyxy)
                )
                temporal_overlap = max(temporal_mask_overlap, temporal_bbox_overlap)
                registration_observation = next(
                    (
                        candidate for candidate in registration_observations
                        if candidate.track_id == track_id
                    ),
                    None,
                )
                displacement = (
                    None if registration_observation is None
                    or registration_observation.position_world_m is None
                    else float(np.linalg.norm(
                        registration_observation.position_world_m
                        - item.position_world_m
                    ))
                )
                similarity = float(np.clip(
                    record[0].dino_feature @ registered.dino_prototype,
                    -1.0, 1.0,
                ))
                ownership_motion_by_object_id[object_id] = direct_track_motion_evidence(
                    detector_score=record[0].detector_score,
                    tracking_score=record[0].tracking_score,
                    dino_similarity=similarity,
                    temporal_2d_overlap=temporal_overlap,
                    position_displacement_m=displacement,
                )
                temporal_mask_overlap_by_object_id[object_id] = temporal_mask_overlap
                temporal_bbox_overlap_by_object_id[object_id] = temporal_bbox_overlap
                temporal_2d_overlap_by_object_id[object_id] = temporal_overlap
                if displacement is not None:
                    motion_displacement_by_object_id[object_id] = displacement
                motion_identity_continuity_by_object_id[object_id] = max(
                    similarity, temporal_overlap
                )
            preprocess_timings['geometry_motion_evidence_ms'] = (perf_counter() - preprocess_started) * 1000
            preprocess_started = perf_counter()
            holding_candidates = []
            holding_overlay_candidates = []
            # Local to this processing frame: never reuse stale depth or TF
            # across frames, including when a new frame has missing input.
            prepared_wrist = None
            for track_id, object_id in matched.items():
                observation = registration_observation_by_track_id.get(track_id)
                mask = detector_masks_by_track_id.get(track_id)
                if observation is None or mask is None:
                    continue
                pixels = int(np.count_nonzero(mask))
                overlap_pixels = int(np.count_nonzero(mask & gripper_raw_mask))
                live_geometry = self._objects.get(object_id)
                if live_geometry is None:
                    wrist_raw = {"available": False, "reason": "object_geometry_unavailable"}
                    relative_3d = {"available": False, "reason": "object_geometry_unavailable"}
                else:
                    if prepared_wrist is None:
                        prepared_wrist = self._prepare_wrist_geometry(stamp_ns=frame_stamp_ns)
                    wrist_raw, relative_3d = self._wrist_geometry_for_object(
                        object_position_world_m=live_geometry.position_world_m,
                        prepared=prepared_wrist,
                    )
                holding_candidates.append({
                    "grasp_geometry": measure_grasp_geometry(
                        None if lifted[track_id][1] is None else lifted[track_id][1].points_world,
                        None if prepared_wrist is None else prepared_wrist[1]),
                    "object_id": str(object_id),
                    "label": str(observation.label),
                    "source": "external_oak_gripper_mask",
                    "oak": {
                        "bbox_xyxy": list(observation.bbox_xyxy),
                        "object_mask_pixels": pixels,
                        "gripper_mask_pixels": int(np.count_nonzero(gripper_raw_mask)),
                        "gripper_overlap_pixels": overlap_pixels,
                        "gripper_overlap_ratio": overlap_pixels / float(max(1, pixels)),
                        "robot_body_overlap_ratio": robot_body_overlap_by_track_id.get(track_id, 0.0),
                    },
                    "wrist": wrist_raw,
                    "relative_3d": relative_3d,
                    "temporal": {
                        "mask_overlap": temporal_mask_overlap_by_object_id.get(object_id),
                        "bbox_overlap": temporal_bbox_overlap_by_object_id.get(object_id),
                        "motion_displacement_m": motion_displacement_by_object_id.get(object_id),
                    },
                })
                holding_overlay_candidates.append({
                    "mask": mask,
                    "bbox_xyxy": observation.bbox_xyxy,
                    "label": str(observation.label),
                    "overlap_ratio": overlap_pixels / float(max(1, pixels)),
                })
            if prepared_wrist is None:
                prepared_wrist = self._prepare_wrist_geometry(stamp_ns=frame_stamp_ns)
            candidate_by_id = {c['object_id']:c for c in holding_candidates}
            for object_id, item in self._objects.items():
                if item.retired:
                    continue
                snapshot = item.submap.snapshot()
                projection = measure_map_projection(snapshot.points_world(item.pose()), prepared_wrist[1])
                if object_id not in candidate_by_id:
                    candidate_by_id[object_id] = dict(object_id=object_id,label=item.label,
                        grasp_geometry={'available':False},source='stored_map_only')
                    holding_candidates.append(candidate_by_id[object_id])
                candidate_by_id[object_id]['map_projection'] = projection
            preprocess_timings['geometry_holding_candidates_ms'] = (perf_counter() - preprocess_started) * 1000
            with self._holding_gate_lock:
                if holding_gate_config.enabled:
                    holding_state = self._holding_contact.observe_candidates(frame_stamp_ns, holding_candidates)
                else:
                    holding_state = self._holding_gate.snapshot()
            held_object_id = holding_state.get("held_object_id")
            protected_held_ids = {held_object_id} - {None}
            released_object_id = holding_state.get("release_settled_object_id")
            if released_object_id:
                self._holding_release_pending.add(released_object_id)
            preprocess_started = perf_counter()
            if self._debug_images_enabled:
                foreground_overlay = draw_oak_gripper_evidence_overlay(
                    foreground_overlay, gripper_raw_mask, holding_overlay_candidates
                )
            preprocess_timings['geometry_holding_overlay_ms'] = (perf_counter() - preprocess_started) * 1000
            preprocess_started = perf_counter()
            if self._debug_images_enabled:
                self._holding_telemetry.write_frame(
                    frame_index=self._frame_index,
                    stamp_ns=frame_stamp_ns,
                    gate=self._holding_snapshot(),
                    candidates=holding_candidates,
                )
            preprocess_timings['geometry_holding_log_ms'] = (perf_counter() - preprocess_started) * 1000
            preprocess_started = perf_counter()
            # The dilated content exclusion protects both the receptacle pose
            # and its shell. Otherwise a tall item inside a basket can lift
            # the basket's 3-D centre even when its voxels are later removed.
            lifted = self._exclude_receptacle_foreground_masks(
                matched, lifted, frame
            )
            pose_lifted = dict(lifted)
            preprocess_timings['geometry_receptacle_filter_ms'] = (perf_counter() - preprocess_started) * 1000
            preprocess_started = perf_counter()
            # Optional saved diagnostics show receptacle protection together
            # with robot/person occlusion: green = retained base,
            # orange = detected foreign object, yellow = its safety margin.
            if self._debug_images_enabled:
                for geometry_mask, foreign_mask, margin_mask in self._receptacle_overlay_masks.values():
                    foreground_overlay[geometry_mask] = (
                        0.78 * foreground_overlay[geometry_mask]
                        + 0.22 * np.asarray((70, 220, 70), dtype=np.float32)
                    ).astype(np.uint8)
                    foreground_overlay[foreign_mask] = (
                        0.35 * foreground_overlay[foreign_mask]
                        + 0.65 * np.asarray((0, 140, 255), dtype=np.float32)
                    ).astype(np.uint8)
                    foreground_overlay[margin_mask] = (
                        0.35 * foreground_overlay[margin_mask]
                        + 0.65 * np.asarray((0, 255, 255), dtype=np.float32)
                    ).astype(np.uint8)
            preprocess_timings['geometry_receptacle_overlay_ms'] = (perf_counter() - preprocess_started) * 1000
            preprocess_started = perf_counter()
            lifted, ownership_status, responsibility_by_track_id = self._resolve_geometry_mask_ownership(
                matched,
                lifted,
                frame,
                motion_evidence_by_object_id=ownership_motion_by_object_id,
            )
            preprocess_timings['geometry_mask_ownership_ms'] = (perf_counter() - preprocess_started) * 1000
            geometry_preprocess_ms = (perf_counter() - geometry_stage_started) * 1e3
            observed_geometry_started = perf_counter()
            registration_seeds = {}
            if calibration.ready:
                from probabilistic_voxel_sg.mapping.object_belief.reference_runtime import reference_observation_candidate
                lo, hi = calibration.depth_config.sensor_depth_range_m
                candidate_trust = {}
                candidate_records = {}
                for track_id, _ in update.candidate_matches:
                    record = lifted.get(track_id)
                    if record is None:
                        continue
                    obs, cloud = record[:2]
                    mask = obs.mask & ~excluded
                    support = mask & np.isfinite(depth) & (depth >= lo) & (depth <= hi)
                    if cloud is not None:
                        uv = cloud.pixels_uv
                        keep = support[uv[:, 1], uv[:, 0]]
                        cloud = replace(cloud, points_world=cloud.points_world[keep],
                            pixels_uv=uv[keep], colors_rgb=cloud.colors_rgb[keep]) if np.any(keep) else None
                    candidate_records[track_id] = (obs, cloud, *record[2:])
                    candidate_trust[track_id] = reference_observation_candidate(
                        detector_score=obs.detector_score, minimum_detector_score=calibration.minimum_detector_score,
                        held=matched.get(track_id) in protected_held_ids,
                        robot_overlap=robot_body_overlap_by_track_id.get(track_id, 0.),
                        human_overlap=human_overlap_by_track_id.get(track_id, 0.),
                        valid_depth_pixels=0 if cloud is None else len(cloud.points_world)
                    ) and support.sum() / max(int(mask.sum()), 1) >= .5
                registration_seeds = self._registration_references.observe(
                    update, candidate_records, frame, trusted_by_track_id=candidate_trust)
            lifting_debug_io_ms = 0.0
            geometry_timing_by_object = {}
            geometry_reference_refresh_ids = set()
            for track_id, object_id in matched.items():
                record = lifted.get(track_id)
                if record is None:
                    continue
                object_geometry_started = perf_counter()
                visibility_and_weights_ms = 0.0
                shape_correction_ms = 0.0
                surface_integration_ms = 0.0
                object_debug_ms = 0.0
                observation, cloud, valid_depth, quality, _ = record
                pixel_responsibility = responsibility_by_track_id.get(
                    track_id, observation.mask.astype(np.float32)
                )
                # Keep historical shell voxels neutral behind a detected
                # container content or its boundary margin. The current
                # depth must not add those points, but its absence must not
                # be read as empty-space evidence either.
                protection = np.zeros_like(observation.mask, dtype=bool)
                overlay_masks = self._receptacle_overlay_masks.get(track_id)
                if overlay_masks is not None:
                    protection = overlay_masks[1] | overlay_masks[2]
                correction_mask = observation.mask | protection
                correction_responsibility = np.asarray(
                    pixel_responsibility, dtype=np.float32
                ).copy()
                correction_responsibility[protection] = 0.0
                pose_record = pose_lifted.get(track_id)
                pose_cloud = None if pose_record is None else pose_record[1]
                pose_quality = quality if pose_record is None else pose_record[3]
                item = self._objects.get(object_id)
                mask_audit = self._mask_audit_by_object_id.get(object_id, {})
                robot_body_overlap = robot_body_overlap_by_track_id.get(track_id, 0.0)
                human_overlap = human_overlap_by_track_id.get(track_id, 0.0)
                pose_measurement = (
                    None if pose_cloud is None or not len(pose_cloud.points_world)
                    else np.median(pose_cloud.points_world, axis=0)
                )
                recovering_geometry = item is not None and item.needs_geometry_recovery
                if recovering_geometry:
                    fresh = prepare_geometry_recovery(
                        item, confirmed_observation=(
                            (observation.detector_score > .5 if object_depth_config is not None
                             else detection_existence_evidence_by_object_id.get(object_id, 0.) > 0.)
                            and quality > 0. and pose_quality > 0.
                        ),
                        points_world=None if cloud is None else cloud.points_world,
                        position_world_m=pose_measurement, track_id=track_id,
                        frame_index=self._frame_index, timestamp_s=frame.timestamp_s,
                    )
                    item.geometry_recovery_diagnostic.update(
                        depth_quality=float(quality), pose_depth_quality=float(pose_quality),
                        positive_detection_evidence=float(detection_existence_evidence_by_object_id.get(object_id, 0.)),
                    )
                    if fresh is None:
                        continue
                    item = fresh
                if item is None:
                    # A registered 2-D identity acquires its 3-D local map at
                    # the first finite measurement; no special pending state.
                    if pose_measurement is None:
                        continue
                    item = LiveObjectGeometry(
                        object_id=object_id,
                        label=observation.label,
                        submap=ObjectSubmap(
                            object_id,
                            observation.label,
                            voxel_size_m=submap_voxel_size_by_label.get(
                                observation.label, default_submap_voxel_size_m
                            ),
                        ),
                        position_world_m=pose_measurement,
                        last_track_id=track_id,
                        last_seen_frame=self._frame_index,
                        last_seen_timestamp_s=frame.timestamp_s,
                        pose_filter=RobustPoseFilter(pose_measurement, frame.timestamp_s),
                        receptacle_role=receptacle_role_by_label.get(
                            observation.label, "none"
                        ),
                        container_height_calibrator=(
                            ContainerHeightCalibrator(
                                required_observations=args.container_height_calibration_observations,
                                margin_m=args.container_height_margin_m,
                            )
                            if receptacle_role_by_label.get(observation.label, "none") != "none"
                            else None
                        ),
                        bbox_top_calibrator=(
                            BBoxTopCalibrator()
                            if receptacle_role_by_label.get(observation.label, "none") != "none"
                            else None
                        ),
                        last_raw_detector_mask=detector_masks_by_track_id.get(
                            track_id, observation.mask
                        ).copy(),
                        last_raw_detector_box_xyxy=tuple(observation.box_xyxy),
                        reliable_bbox_xyxy=tuple(observation.box_xyxy),
                    )
                    self._objects[object_id] = item
                    item.reference_required_for_publication = bool(calibration.ready)
                    seed = registration_seeds.get(object_id)
                    if seed is not None:
                        seed.submap.object_id = object_id
                        item.submap = seed.submap
                        item.position_world_m = seed.pose()[:3, 3].copy()
                        item.pose_filter = RobustPoseFilter(item.position_world_m, frame.timestamp_s)
                        calibration.adopt_registration_reference(object_id, seed)
                snapshot_before_update = item.submap.snapshot()
                snapshot_pose_before_update = item.pose().copy()
                direct_motion = ownership_motion_by_object_id.get(object_id, 0.0)
                projected_overlap = projected_overlap_by_object_id.get(object_id)
                temporal_2d_overlap = temporal_2d_overlap_by_object_id.get(object_id)
                motion_displacement = motion_displacement_by_object_id.get(object_id)
                if recovering_geometry:
                    # Fresh geometry starts in the measured frame, not from
                    # the exhausted map's pose/motion history.
                    direct_motion = 0.0
                    projected_overlap = None
                    temporal_2d_overlap = None
                    motion_displacement = None
                surface_support = 1.0
                occlusion_probability = 0.0
                visibility_started = perf_counter()
                if len(snapshot_before_update.voxel_indices_object):
                    visibility = object_visibility_probability(
                        snapshot_before_update, frame, T_world_object=item.pose()
                    )
                    occlusion_probability = visibility.mean_occluded_probability
                    surface_support = visibility.mean_surface_probability
                    self._store_depth_diagnostics(item, visibility)
                else:
                    item.visibility_probability = 1.0
                    item.surface_probability = None
                visibility_and_weights_ms += (
                    perf_counter() - visibility_started
                ) * 1e3
                foreground_occlusion = foreground_occlusion_probability(
                    depth_occlusion=occlusion_probability,
                    robot_overlap=robot_body_overlap,
                    human_overlap=human_overlap,
                )
                reliable_observation = reliable_observation_probability(
                    foreground_occlusion,
                    exponent=foreground_occlusion_config.reliability_exponent,
                )
                # Containers are allowed to move in the world.  Their shell
                # height is nevertheless stable in their own coordinates, so
                # calibrate from early clear content-excluded observations and
                # reject later points above/below that local shell envelope.
                # The raw median gives a provisional local origin first; the
                # final pose is recomputed from the retained shell points.
                item.container_height_excluded_points = 0
                height_calibrator = item.container_height_calibrator
                if height_calibrator is not None and pose_measurement is not None:
                    provisional_pose = item.pose()
                    provisional_pose[:3, 3] = pose_measurement
                    if pose_cloud is not None and foreground_occlusion <= 0.10:
                        if item.bbox_top_calibrator is not None:
                            item.bbox_top_calibrator.observe(
                                pose_cloud.points_world[:, 2] - provisional_pose[2, 3],
                                int(mask_audit.get("raw_mask_pixels", len(pose_cloud.points_world))),
                            )
                        height_calibrator.observe(
                            pose_cloud.points_world, provisional_pose
                        )
                    if height_calibrator.ready:
                        if pose_cloud is not None:
                            pose_keep = height_calibrator.keep_mask(
                                pose_cloud.points_world, provisional_pose
                            )
                            item.container_height_excluded_points = int(
                                len(pose_keep) - np.count_nonzero(pose_keep)
                            )
                            pose_cloud = self._filter_cloud_by_point_mask(
                                pose_cloud, pose_keep
                            )
                        if cloud is not None:
                            cloud_keep = height_calibrator.keep_mask(
                                cloud.points_world, provisional_pose
                            )
                            cloud = self._filter_cloud_by_point_mask(cloud, cloud_keep)
                        pose_measurement = (
                            None if pose_cloud is None else np.median(
                                pose_cloud.points_world, axis=0
                            )
                        )
                # Partial foreground overlap continuously reduces pose recovery;
                # shape fusion remains more conservative so retained voxels can
                # move without absorbing foreground-contaminated depth.
                effective_direct_motion = direct_motion * reliable_observation
                pose_weight, shape_weight, geometry_support = (
                    pose_and_shape_measurement_weights(
                        detector_score=observation.detector_score,
                        depth_quality=pose_quality,
                        reliable_observation=reliable_observation,
                        surface_support=surface_support,
                        direct_motion=direct_motion,
                        responsibility_support=float(mask_audit.get(
                            "geometry_responsibility_support", 1.0
                        )),
                        has_pose_measurement=(pose_measurement is not None),
                        has_shape_measurement=(
                            cloud is not None and len(cloud.points_world) > 0
                        ),
                    )
                )
                fast_weight = fast_relocalization_weight(
                    detector_score=observation.detector_score,
                    depth_quality=pose_quality,
                    effective_direct_motion=effective_direct_motion,
                    is_receptacle=(item.receptacle_role != "none"),
                    response_gain=args.fast_relocalization_response_gain,
                )
                pose_weight = max(pose_weight, fast_weight)
                reference_bbox = (
                    tuple(observation.box_xyxy)
                    if item.reliable_bbox_xyxy is None
                    else item.reliable_bbox_xyxy
                )
                bbox_diagnostics = bbox_motion_diagnostics(
                    reference_bbox,
                    tuple(observation.box_xyxy),
                    observation_reliability=reliable_observation,
                )
                motion_consistency = (
                    None if motion_displacement is None
                    else motion_consistency_probability(
                        bbox_motion_probability=bbox_diagnostics.motion_probability,
                        displacement_3d_m=motion_displacement,
                    )
                )
                item.last_reliable_bbox_xyxy = reference_bbox
                item.current_bbox_xyxy = tuple(observation.box_xyxy)
                item.bbox_center_displacement_ratio = (
                    bbox_diagnostics.center_displacement_ratio
                )
                item.bbox_scale_change = bbox_diagnostics.scale_change
                item.bbox_motion_probability = bbox_diagnostics.motion_probability
                item.motion_consistency_probability = motion_consistency
                item.pose_weight_before_2d_motion_consistency = pose_weight
                # A stationary 2D box does not imply that the filtered 3D pose
                # has already caught up with the depth measurement.  Keep pose
                # correction active; use 2D/3D motion consistency only to make
                # shape fusion conservative while the geometry is uncertain.
                shape_weight = apply_motion_consistency_weight(
                    shape_weight, motion_consistency
                )
                item.pose_weight_after_2d_motion_consistency = pose_weight
                item.persistent_memory_updated = False
                item.bbox_reference_update_weight = 0.0
                if object_id == held_object_id and pose_measurement is not None:
                    # Held permits the existing camera pose correction despite
                    # occlusion; no invented gripper-relative pose is substituted.
                    pose_weight = max(pose_weight, float(observation.detector_score) * float(pose_quality))
                if pose_measurement is not None:
                    self._holding_release_pending.discard(object_id)
                # A confirmed move lands at the new place. The Student-t gate
                # treats a large jump as a depth outlier and left the object
                # part-way between places, frozen there if it was then hidden
                # (carrot into a closed fridge; carrot box half over the stove).
                if pose_measurement is not None and human_overlap <= 0.0 and object_id != held_object_id:
                    snap, item.pending_relocation_m = relocation_snap(
                        pose_measurement, item.position_world_m, item.pending_relocation_m,
                        confirmed=geometry_reasons.get(track_id) in ("confirmed_reassociation", "confirmed_reactivation"),
                        pose_weight=pose_weight)
                    if snap:
                        item.pose_filter = RobustPoseFilter(pose_measurement, frame.timestamp_s)
                        item.object_box_tracker = ObjectBoxTracker()
                        item.pose_relocated_frame = self._frame_index
                pose_update = item.pose_filter.update(
                    pose_measurement,
                    frame.timestamp_s,
                    pose_quality,
                    measurement_weight=pose_weight,
                )
                item.position_world_m = pose_update.position_world_m
                item.depth_measurement_weight = pose_update.measurement_weight
                if pose_measurement is not None and pose_update.measurement_weight > 0.0:
                    item.persistent_memory_updated = registrar.commit_registered_memory(
                        object_id, registration_observation_by_track_id[track_id],
                        position_world_m=item.position_world_m,
                    )
                    if item.persistent_memory_updated:
                        item.reliable_bbox_xyxy = registrar.registered_object(object_id).memory_bbox_xyxy
                        item.bbox_reference_update_weight = 1.0
                item.occlusion_probability = occlusion_probability
                item.depth_occlusion_probability = occlusion_probability
                item.human_overlap_ratio = human_overlap
                item.foreground_occlusion_probability = foreground_occlusion
                item.reliable_observation_probability = reliable_observation
                item.geometry_support_probability = geometry_support
                item.geometry_measurement_weight = shape_weight
                item.direct_motion_evidence = direct_motion if len(snapshot_before_update.voxel_indices_object) else None
                item.effective_direct_motion_evidence = (
                    effective_direct_motion
                    if len(snapshot_before_update.voxel_indices_object) else None
                )
                item.fast_relocalization_weight = fast_weight
                item.old_projection_overlap = projected_overlap
                item.visible_old_projection_overlap = projected_overlap
                item.raw_old_projection_overlap = raw_projected_overlap_by_object_id.get(object_id)
                item.temporal_raw_mask_overlap = temporal_mask_overlap_by_object_id.get(object_id)
                item.temporal_bbox_overlap = temporal_bbox_overlap_by_object_id.get(object_id)
                item.temporal_2d_overlap = temporal_2d_overlap
                item.direct_motion_displacement_m = motion_displacement
                item.direct_motion_displacement_evidence = (
                    None if motion_displacement is None
                    else float(1.0 - np.exp(-0.5 * (motion_displacement / 0.05) ** 2))
                )
                item.direct_motion_identity_continuity = (
                    motion_identity_continuity_by_object_id.get(object_id)
                )
                item.empty_space_probability = None
                item.field_of_view_fraction = None
                item.valid_depth_fraction = None
                item.mean_empty_probability = None
                item.negative_existence_evidence = None
                item.empirical_object_log_odds_evidence = None
                item.negative_depth_evidence = None
                item.last_track_id = track_id
                item.last_seen_frame = self._frame_index
                item.last_seen_timestamp_s = frame.timestamp_s
                item.last_raw_detector_mask = detector_masks_by_track_id.get(
                    track_id, observation.mask
                ).copy()
                item.last_raw_detector_box_xyxy = tuple(observation.box_xyxy)
                item.last_mask_pixels = int(np.count_nonzero(observation.mask))
                item.last_valid_depth_pixels = int(np.count_nonzero(valid_depth))
                item.robot_body_overlap_ratio = robot_body_overlap
                component = depth_components_by_track_id.get(track_id)
                if component is not None:
                    item.depth_component_input_pixels = component.input_pixels
                    item.depth_component_retained_pixels = component.retained_pixels
                    item.depth_component_reason = component.reason
                (
                    item.workspace_countertop_removed_points,
                    item.workspace_sink_removed_points,
                    item.workspace_geometry_hidden,
                ) = self._workspace_filter_by_track_id.get(track_id, (0, 0, False))
                item.raw_mask_pixels = int(mask_audit.get(
                    "raw_mask_pixels", item.last_mask_pixels
                ))
                item.foreground_excluded_pixels = int(mask_audit.get(
                    "foreground_excluded_pixels", 0
                ))
                item.foreign_object_mask_pixels = int(mask_audit.get(
                    "foreign_object_mask_pixels", 0
                ))
                item.foreign_object_margin_pixels = int(mask_audit.get(
                    "foreign_object_margin_pixels", 0
                ))
                item.final_geometry_mask_pixels = int(mask_audit.get(
                    "final_geometry_mask_pixels", item.last_mask_pixels
                ))
                item.geometry_responsibility_support = float(mask_audit.get(
                    "geometry_responsibility_support", 1.0
                ))
                item.lifted_point_count = 0 if cloud is None else int(len(cloud.points_world))
                # Box observations are transient: motion can freeze shape fusion
                # without freezing the visible box. Occlusion gates the box below.
                item.box_observation_points = None if cloud is None else cloud.points_world.copy()
                item.box_observation_frame = self._frame_index
                # The object-belief path must not absorb holding/foreground
                # or fast-motion observations into its future trusted map.
                # Pose tracking itself remains active for relocation.
                if object_depth_config is not None and self._object_reference is not None:
                    anchor_policy = self._object_reference.config
                    moving = (pose_measurement is not None and np.linalg.norm(
                        pose_measurement-snapshot_pose_before_update[:3, 3]) > anchor_policy.anchor_maximum_step_m)
                    # Soft depth reliability already scales shape_weight above;
                    # do not additionally reject all fusion below a fixed cutoff.
                    if (object_id in protected_held_ids or robot_body_overlap > 0. or human_overlap > 0.
                            or moving):
                        shape_weight = 0.
                        item.geometry_measurement_weight = 0.
                correction_started = perf_counter()
                correction = item.submap.update_from_masked_depth(
                    frame,
                    correction_mask,
                    item.pose(),
                    sequence_id=self._frame_index,
                    observation_weight=shape_weight,
                    pixel_responsibility=correction_responsibility,
                )
                shape_correction_ms = (perf_counter() - correction_started) * 1e3
                item.shape_strengthened_voxel_count = correction.strengthened_voxel_count
                item.shape_weakened_voxel_count = correction.weakened_voxel_count
                item.shape_occluded_voxel_count = correction.occluded_voxel_count
                if cloud is not None and len(cloud.points_world) and shape_weight > 0.0:
                    integration_started = perf_counter()
                    item.aabb_bootstrap.observe(
                        cloud.points_world, item.pose(), self._frame_index
                    )
                    integration = item.submap.integrate_surface(
                        cloud.points_world, cloud.colors_rgb, item.pose(),
                        sequence_id=self._frame_index,
                        observation_weight=shape_weight,
                        reinforce_existing=False,
                    )
                    item.integrated_voxel_count = integration.observed_voxel_count
                    item.allocated_voxel_count = integration.allocated_voxel_count
                    surface_integration_ms = (
                        perf_counter() - integration_started
                    ) * 1e3
                else:
                    item.integrated_voxel_count = 0
                    item.allocated_voxel_count = 0
                item.shape_updated = bool(item.integrated_voxel_count)
                item.geometry_update_reason = (
                    geometry_unavailable_reason_by_track_id[track_id]
                    if track_id in geometry_unavailable_reason_by_track_id
                    else geometry_reasons[track_id] + "_weighted"
                )
                if recovering_geometry:
                    self._objects[object_id].geometry_recovery_diagnostic.update(
                        shape_weight=float(shape_weight),
                        foreground_occlusion_probability=float(foreground_occlusion),
                        allocated_voxel_count=item.submap.allocated_voxel_count,
                        active_voxel_count=item.submap.active_voxel_count,
                        reason="no_surface_integration",
                    )
                    committed = item.shape_updated and commit_geometry_recovery(
                        self._objects, self._archived_geometry, object_id,
                        workspace_model=self._workspace_calibrator.model,
                        clip_countertop_xy_when_anchored=False,
                        coordinate_percentiles=workspace_config.xy_percentiles,
                    )
                    if not committed:
                        continue
                if item.shape_updated and item.submap.active_voxel_count > 0:
                    geometry_reference_refresh_ids.add(object_id)
                if (object_depth_config is not None and self._object_reference is not None
                        and object_id not in registration_seeds):
                    # Paired reference uses the existing map and current stable mask.
                    # Its capture frame is NEVER a calibration/evidence sample.
                    anchor_exclusion = model_rgb_exclusion | foreground_mask
                    anchor_mask = np.asarray(observation.mask, dtype=bool).copy()
                    anchor_mask &= ~anchor_exclusion
                    from probabilistic_voxel_sg.mapping.object_belief.reference_runtime import normal_association_candidate
                    lo, hi = self._object_reference.depth_config.sensor_depth_range_m
                    calibration_support = (anchor_mask & np.isfinite(frame.depth_m)
                        & (frame.depth_m >= lo) & (frame.depth_m <= hi))
                    # Reference trust is independent of geometry fusion and
                    # does not fit per-object distribution parameters.
                    calibration_trusted = normal_association_candidate(
                        active_voxels=item.submap.active_voxel_count,
                        detector_score=observation.detector_score,
                        minimum_detector_score=self._object_reference.minimum_detector_score,
                        held=object_id in protected_held_ids,
                        robot_overlap=robot_body_overlap, human_overlap=human_overlap,
                        valid_depth_pixels=int(np.count_nonzero(calibration_support)))
                    self._object_reference.observe_associated(
                        item, frame, anchor_mask, anchor_exclusion,
                        frame_index=self._frame_index, measured_position=pose_measurement,
                        trusted=calibration_trusted,
                    )
                if not self._debug_images_enabled:
                    item.lifting_debug_jpeg = None
                else:
                    lifting_debug_started = perf_counter()
                    item.lifting_debug_jpeg = self._write_lifting_debug_board(
                        bgr, frame, item, observation, valid_depth,
                        detector_masks_by_track_id.get(track_id),
                    )
                    object_debug_ms = (
                        perf_counter() - lifting_debug_started
                    ) * 1e3
                    lifting_debug_io_ms += object_debug_ms
                object_total_ms = (perf_counter() - object_geometry_started) * 1e3
                geometry_timing_by_object[str(object_id)] = {
                    "label": str(observation.label),
                    "track_id": int(track_id),
                    "total_ms": object_total_ms,
                    "visibility_and_weights_ms": visibility_and_weights_ms,
                    "shape_correction_ms": shape_correction_ms,
                    "surface_integration_ms": surface_integration_ms,
                    "debug_jpeg_ms": object_debug_ms,
                    "other_ms": max(
                        0.0,
                        object_total_ms
                        - visibility_and_weights_ms
                        - shape_correction_ms
                        - surface_integration_ms
                        - object_debug_ms,
                    ),
                    "masked_depth_points": item.lifted_point_count,
                    "integrated_voxel_count": item.integrated_voxel_count,
                    "stored_voxel_count": int(item.submap.allocated_voxel_count),
                }
            observed_geometry_ms = (perf_counter() - observed_geometry_started) * 1e3
            points, colors, statuses = [], [], []
            held_after_track_change = {
                snapshot.object_id for snapshot in update.reassociation_hypotheses
            }
            # Absence becomes negative evidence only when the saved object
            # surface is actually visible as empty depth.  A foreground surface
            # (robot arm/person) yields occlusion probability instead and adds
            # no deletion evidence.
            missing_evidence_started = perf_counter()
            # Keep historical status fields empty for existing log readers.
            unassociated_voxel_evaluations = {}
            empirical_voxel_updates = {}
            empirical_ism_audit_paths = {}
            if self._object_reference is not None:
                self._object_reference.bind_registered(self._objects)
            for object_id, item in self._objects.items():
                if item.retired:
                    if object_depth_config is not None:
                        item.object_depth_belief = {"gate_reason": "retired", "log_odds_evidence": 0.0,
                                                   "fit_status": object_depth_config.fit_status}
                    continue
                if object_id not in matched_track_by_object_id:
                    # Do not fuse recovery observations across unconfirmed gaps.
                    item.geometry_recovery = None
                if object_depth_config is not None:
                    bootstrap = self._object_reference
                    prepared = None
                    observation_gate_reason = None
                    protected = (object_id in update.missing_evidence_hold_object_ids
                        or object_id in matched_track_by_object_id or object_id in protected_held_ids)
                    directly_associated = any(oid == object_id for _, oid in update.direct_matches)
                    reassociation_confirmed = any(oid == object_id for _, oid in update.confirmed_reassociations)
                    defer_hypothesis = (object_depth_config.defer_reassociation_absence_evidence
                        and object_id in held_after_track_change
                        and object_id not in matched_track_by_object_id
                        and object_id not in protected_held_ids
                        and object_id not in geometry_reference_refresh_ids)
                    if bootstrap is not None:
                        prepared, observation_gate_reason = prepare_object_absence_evidence(
                            item, bootstrap, frame, model_rgb_exclusion | foreground_mask,
                            objects=self._objects, protected=protected,
                            confirmed_observation=object_id in geometry_reference_refresh_ids,
                            directly_associated=object_id in matched_track_by_object_id,
                            held=object_id in protected_held_ids, defer=defer_hypothesis)
                        if bootstrap.ready:
                            bootstrap.initialize_belief(object_id, registrar)
                    update_object_depth_belief(
                        item, registrar, frame, config=(bootstrap.runtime_depth_config(object_id) or bootstrap.depth_config or object_depth_config)
                            if bootstrap is not None else object_depth_config,
                        exclusion_mask=model_rgb_exclusion | foreground_mask,
                        protected=protected,
                        reassociation_hypothesis=object_id in held_after_track_change,
                        directly_associated=directly_associated,
                        reassociation_confirmed=reassociation_confirmed,
                        observation_gate_reason=observation_gate_reason,
                        confirmed_observation=object_id in geometry_reference_refresh_ids,
                        associated_reset_log_odds=bootstrap.policy["initial_log_odds"] if bootstrap is not None else None,
                        held=object_id in protected_held_ids,
                        prepared_evidence=prepared,
                        minimum_combined_evidence_nats=bootstrap.policy["minimum_combined_evidence_nats"]
                            if bootstrap is not None and getattr(bootstrap, "clip_combined_evidence", True) else None,
                    )
                    if bootstrap is not None:
                        item.object_depth_belief.update(bootstrap.anchor_status(object_id))
                        if protected and not defer_hypothesis:
                            item.empirical_reference_snapshot = None
                            item.object_belief_reference_pose = None
                        elif prepared is not None:
                            anchor = bootstrap.runtime_anchor(object_id)
                            item.empirical_reference_snapshot = anchor.snapshot
                            item.object_belief_reference_pose = anchor.pose.copy()
                        bootstrap.log_posterior({"object_id": object_id, "timestamp_s": frame.timestamp_s,
                            "mode": bootstrap.mode, "depth": item.object_depth_belief})
                    continue
            missing_evidence_ms = (perf_counter() - missing_evidence_started) * 1e3
            geometry_and_belief_ms = (perf_counter() - stage_started) * 1e3
            stage_started = perf_counter()
            projection_overlay_path = (
                None
                if not self._debug_images_enabled
                else self._write_projection_debug_overlay(bgr, frame)
            )
            projection_debug_overlay_ms = (perf_counter() - stage_started) * 1e3
            stage_started = perf_counter()
            reassociation_probability = {
                snapshot.object_id: snapshot.same_object_probability
                for snapshot in update.reassociation_hypotheses
            }
            active_aabbs = []
            for object_id, item in sorted(self._objects.items()):
                if item.last_seen_frame != self._frame_index:
                    item.persistent_memory_updated = False
                    item.bbox_reference_update_weight = 0.0
                    item.shape_updated = False
                    item.geometry_update_reason = (
                        "retired_after_voxel_absence" if item.retired else
                        "held_after_track_change"
                        if object_id in held_after_track_change
                        else "empirical_voxel_evidence"
                        if object_id in empirical_voxel_updates
                        else "empty_space_evidence"
                        if item.empty_space_probability is not None
                        else "not_observed"
                    )
                belief = registrar.registered_object(object_id)
                probability = belief.existence_probability
                prior_belief = existence_prior_by_object_id.get(object_id)
                current_observation = registration_observation_by_track_id.get(
                    matched_track_by_object_id.get(object_id, -1)
                )
                snapshot = item.submap.snapshot()
                final_geometry = finalize_world_geometry(
                    object_id,
                    item.label,
                    (np.empty((0, 3)) if item.retired else snapshot.points_world(item.pose())),
                    snapshot.voxel_size_m,
                    workspace_model=self._workspace_calibrator.model,
                    # Do not switch XY clipping when the point median crosses
                    # the countertop boundary. Keep floor/noise filtering only.
                    clip_countertop_xy_when_anchored=False,
                    coordinate_percentiles=workspace_config.xy_percentiles,
                    remove_box_outliers=True,
                )
                box_geometry, aabb_source = (final_geometry, "retired") if item.retired else item.aabb_bootstrap.resolve(
                    final_geometry, object_id, item.label, item.pose(),
                    snapshot.voxel_size_m,
                    workspace_model=self._workspace_calibrator.model,
                    clip_countertop_xy_when_anchored=False,
                    coordinate_percentiles=workspace_config.xy_percentiles,
                    remove_box_outliers=True,
                )
                aabb = box_geometry.aabb
                if item.bbox_top_calibrator is not None and item.bbox_top_calibrator.ready:
                    aabb = lower_bbox_top(
                        aabb, item.position_world_m[2] + item.bbox_top_calibrator.upper_m
                    )
                bbox_top_applied = aabb is not box_geometry.aabb
                box_reliable = None
                if item.receptacle_role == "none":
                    observed_now = item.box_observation_frame == self._frame_index
                    box_reliable = (
                        observed_now
                        and (item.reliable_observation_probability or 0.) >= object_box_config.minimum_reliability
                        and (item.foreground_occlusion_probability or 0.) <= object_box_config.maximum_occlusion
                        and (item.depth_occlusion_probability or 0.) <= object_box_config.maximum_occlusion
                        and item.human_overlap_ratio <= .01
                        and item.robot_body_overlap_ratio <= .01
                    )
                    tracked_box = item.object_box_tracker.update(
                        object_id, item.label, item.pose(), box_geometry.points_world,
                        item.box_observation_points if observed_now else None,
                        snapshot.voxel_size_m, reliable=box_reliable, config=object_box_config,
                        active_points_cleaned=True,
                    )
                    if tracked_box is not None:
                        aabb = tracked_box
                # Candidate lifetime is intentionally short, but a registered
                # object's map must not flicker out after the same timeout.
                # A retired map is history, even if one voxel remains active.
                retained_after_missing = True
                graph_active = scene_graph_active({
                    "geometry_lifecycle": "retired" if item.retired else "live",
                    "existence_probability": probability,
                    **({"scene_graph_active": not item.retired} if object_depth_config is not None else {}),
                }, args.active_object_probability)
                reference_ready = (not item.reference_required_for_publication
                    or calibration.publication_ready(object_id))
                graph_active = graph_active and reference_ready
                if graph_active and retained_after_missing:
                    world, head_hidden = self._filter_head_occluded_object_voxels(
                        final_geometry.points_world, frame, model_rgb_exclusion
                    )
                    item.workspace_stale_voxel_removed_count = (
                        final_geometry.workspace_removed_count
                        + final_geometry.countertop_xy_removed_count
                        + final_geometry.percentile_removed_count
                        + final_geometry.box_outlier_removed_count
                    )
                    item.robot_head_hidden_voxel_count = head_hidden
                    if len(world):
                        points.append(world)
                        colors.append(np.broadcast_to(np.asarray(object_color_rgb(object_id), dtype=np.uint8), (len(world), 3)).copy())
                    if aabb is not None:
                        active_aabbs.append(aabb)
                else:
                    item.workspace_stale_voxel_removed_count = 0
                    item.robot_head_hidden_voxel_count = 0
                statuses.append({
                    "object_id": object_id, "label": item.label, "existence_probability": probability,
                    "geometry_lifecycle": "retired" if item.retired else "live",
                    "scene_graph_active": graph_active,
                    "comparison_reference_ready": reference_ready,
                    "geometry_reactivated": object_id in update.reactivated_object_ids,
                    "archived_active_voxel_count": (
                        item.submap.active_voxel_count if item.retired else
                        self._archived_geometry[object_id].submap.active_voxel_count
                        if object_id in self._archived_geometry else 0
                    ),
                    "aabb_source": aabb_source,
                    "pose_relocated": item.pose_relocated_frame == self._frame_index,
                    # The box the spatial relations used this frame (debugging relation lag).
                    "relation_aabb": None if aabb is None else {
                        "min_xyz": [float(v) for v in aabb.min_xyz], "max_xyz": [float(v) for v in aabb.max_xyz],
                        "box_reliable": box_reliable, "box_update": dict(item.object_box_tracker.diagnostic)},
                    "geometry_recovery_pending": item.geometry_recovery is not None,
                    "geometry_recovery": geometry_recovery_status(item, self._frame_index),
                    "bbox_top_calibration": (
                        None if item.bbox_top_calibrator is None else item.bbox_top_calibrator.status()
                    ),
                    "bbox_top_coordinate_frame": "object_local_z",
                    "bbox_top_original_z_max": (
                        None if box_geometry.aabb is None else float(box_geometry.aabb.max_xyz[2])
                    ),
                    "bbox_top_applied": bbox_top_applied,
                    "world_obb": None,
                    "bbox_orientation": "world_axes",
                    "object_box_update": item.object_box_tracker.diagnostic,
                    "bbox_outlier_removed_points": box_geometry.box_outlier_removed_count,
                    "aabb_bootstrap_observation_frame": item.aabb_bootstrap.observation_frame,
                    "world_aabb": None if aabb is None else {
                        "min_xyz": aabb.min_xyz.tolist(),
                        "max_xyz": aabb.max_xyz.tolist(),
                        "source_voxel_count": aabb.source_voxel_count,
                    },
                    "existence_log_odds": belief.existence_log_odds,
                    "existence_prior_probability": (
                        None
                        if prior_belief is None
                        else prior_belief.existence_probability
                    ),
                    "existence_prior_log_odds": (
                        None
                        if prior_belief is None
                        else prior_belief.existence_log_odds
                    ),
                    "existence_log_odds_delta": (
                        None
                        if prior_belief is None
                        else belief.existence_log_odds
                        - prior_belief.existence_log_odds
                    ),
                    "positive_detection_evidence": (
                        0.0 if object_depth_config is not None else
                        detection_existence_evidence_by_object_id.get(
                            object_id, 0.0
                        )
                    ),
                    "current_detection_confidence": (
                        None
                        if current_observation is None
                        else current_observation.detection_confidence
                    ),
                    "visual_color_rgb": list(object_color_rgb(object_id)),
                    "existence_belief_source": "mapping.registry",
                    "observed": item.last_seen_frame == self._frame_index,
                    "retained_after_missing": retained_after_missing,
                    "tracker_track_id": item.last_track_id,
                    "position_world_m": item.position_world_m.tolist(),
                    "receptacle_role": item.receptacle_role,
                    "raw_mask_pixels": item.raw_mask_pixels,
                    "foreground_excluded_pixels": item.foreground_excluded_pixels,
                    "foreign_object_mask_pixels": item.foreign_object_mask_pixels,
                    "foreign_object_margin_pixels": item.foreign_object_margin_pixels,
                    "final_geometry_mask_pixels": item.final_geometry_mask_pixels,
                    "container_height_calibration_observations": (
                        None if item.container_height_calibrator is None
                        else item.container_height_calibrator.observation_count
                    ),
                    "container_local_height_lower_m": (
                        None if item.container_height_calibrator is None
                        else item.container_height_calibrator.lower_m
                    ),
                    "container_local_height_upper_m": (
                        None if item.container_height_calibrator is None
                        else item.container_height_calibrator.upper_m
                    ),
                    "container_height_excluded_points": item.container_height_excluded_points,
                    "geometry_responsibility_support": item.geometry_responsibility_support,
                    "workspace_countertop_removed_points": item.workspace_countertop_removed_points,
                    "workspace_sink_removed_points": item.workspace_sink_removed_points,
                    "workspace_geometry_hidden": item.workspace_geometry_hidden,
                    "workspace_stale_voxel_removed_count": item.workspace_stale_voxel_removed_count,
                    "robot_head_hidden_voxel_count": item.robot_head_hidden_voxel_count,
                    "robot_body_overlap_ratio": item.robot_body_overlap_ratio,
                    "human_overlap_ratio": item.human_overlap_ratio,
                    "depth_occlusion_probability": item.depth_occlusion_probability,
                    "foreground_occlusion_probability": item.foreground_occlusion_probability,
                    "reliable_observation_probability": item.reliable_observation_probability,
                    "geometry_measurement_weight": item.geometry_measurement_weight,
                    "depth_component_input_pixels": item.depth_component_input_pixels,
                    "depth_component_retained_pixels": item.depth_component_retained_pixels,
                    "depth_component_reason": item.depth_component_reason,
                    "direct_motion_evidence": item.direct_motion_evidence,
                    "old_projection_overlap": item.old_projection_overlap,
                    "raw_old_projection_overlap": item.raw_old_projection_overlap,
                    "visible_old_projection_overlap": item.visible_old_projection_overlap,
                    "effective_direct_motion_evidence": item.effective_direct_motion_evidence,
                    "fast_relocalization_weight": item.fast_relocalization_weight,
                    "temporal_raw_mask_overlap": item.temporal_raw_mask_overlap,
                    "temporal_bbox_overlap": item.temporal_bbox_overlap,
                    "temporal_2d_overlap": item.temporal_2d_overlap,
                    "direct_motion_displacement_m": item.direct_motion_displacement_m,
                    "direct_motion_displacement_evidence": item.direct_motion_displacement_evidence,
                    "direct_motion_identity_continuity": item.direct_motion_identity_continuity,
                    "last_reliable_bbox_xyxy": (
                        None if item.last_reliable_bbox_xyxy is None
                        else list(item.last_reliable_bbox_xyxy)
                    ),
                    "current_bbox_xyxy": (
                        None if item.current_bbox_xyxy is None
                        else list(item.current_bbox_xyxy)
                    ),
                    "bbox_reference_update_weight": item.bbox_reference_update_weight,
                    "persistent_memory_updated": item.persistent_memory_updated,
                    "persistent_memory_bbox_xyxy": belief.memory_bbox_xyxy,
                    "bbox_center_displacement_ratio": item.bbox_center_displacement_ratio,
                    "bbox_scale_change": item.bbox_scale_change,
                    "bbox_motion_probability": item.bbox_motion_probability,
                    "motion_consistency_probability": item.motion_consistency_probability,
                    "pose_weight_before_2d_motion_consistency": item.pose_weight_before_2d_motion_consistency,
                    "pose_weight_after_2d_motion_consistency": item.pose_weight_after_2d_motion_consistency,
                    "mask_pixels": item.last_mask_pixels, "valid_depth_pixels": item.last_valid_depth_pixels,
                    "local_active_voxel_count": 0 if item.retired else item.submap.active_voxel_count,
                    "geometry_updated": item.shape_updated,
                    "geometry_update_reason": item.geometry_update_reason,
                    "depth_measurement_weight": item.depth_measurement_weight,
                    "visibility_probability": item.visibility_probability,
                    "field_of_view_fraction": item.field_of_view_fraction,
                    "valid_depth_fraction": item.valid_depth_fraction,
                    "mean_empty_probability": item.mean_empty_probability,
                    "occlusion_probability": item.occlusion_probability,
                    "geometry_support_probability": item.geometry_support_probability,
                    "empty_space_probability": item.empty_space_probability,
                    "negative_existence_evidence": item.negative_existence_evidence,
                    "empirical_object_log_odds_evidence": (
                        empirical_voxel_updates[object_id].object_log_odds_evidence
                        if object_id in empirical_voxel_updates else None
                    ),
                    "empirical_reference_voxel_count": (
                        empirical_voxel_updates[object_id].reference_voxel_count
                        if object_id in empirical_voxel_updates else None
                    ),
                    "empirical_valid_voxel_coverage": (
                        item.empirical_valid_voxel_coverage
                        if object_id in empirical_voxel_updates else None
                    ),
                    "empirical_object_evidence_gated": (
                        empirical_voxel_updates[object_id].object_evidence_gated
                        if object_id in empirical_voxel_updates else None
                    ),
                    "negative_depth_evidence": item.negative_depth_evidence,
                    "unassociated_voxel_evaluation": (
                        None
                        if object_id not in unassociated_voxel_evaluations
                        else unassociated_voxel_evaluations[object_id].to_dict()
                    ),
                    "object_depth_belief": item.object_depth_belief,
                    "empirical_voxel_update": (
                        None
                        if object_id not in empirical_voxel_updates
                        else empirical_voxel_updates[object_id].to_dict()
                    ),
                    "empirical_ism_voxel_audit_npz": (
                        empirical_ism_audit_paths.get(object_id)
                    ),
                    "surface_probability": item.surface_probability,
                    "depth_projected_median_m": item.depth_projected_median_m,
                    "depth_measured_median_m": item.depth_measured_median_m,
                    "depth_residual_median_m": item.depth_residual_median_m,
                    "depth_residual_p10_m": item.depth_residual_p10_m,
                    "depth_residual_p90_m": item.depth_residual_p90_m,
                    "shape_strengthened_voxel_count": item.shape_strengthened_voxel_count,
                    "shape_weakened_voxel_count": item.shape_weakened_voxel_count,
                    "shape_occluded_voxel_count": item.shape_occluded_voxel_count,
                    "lifted_point_count": item.lifted_point_count,
                    "integrated_voxel_count": item.integrated_voxel_count,
                    "allocated_voxel_count": item.allocated_voxel_count,
                    "lifting_debug_jpeg": item.lifting_debug_jpeg,
                    "reassociation_probability": reassociation_probability.get(object_id),
                    "input": "live_foundation_models",
                })
            status_assembly_ms = (perf_counter() - stage_started) * 1e3
            output_prepare_started = perf_counter()
            joined_points = np.concatenate(points) if points else np.empty((0, 3), dtype=np.float64)
            joined_colors = np.concatenate(colors) if colors else np.empty((0, 3), dtype=np.uint8)
            frontmost = camera_frontmost_indices(
                joined_points, frame.intrinsics, frame.pose
            )
            output_cloud_prepare_ms = (perf_counter() - output_prepare_started) * 1e3
            foreground_debug_io_ms = 0.0
            foreground_debug_path = None
            if self._debug_images_enabled:
                foreground_debug_started = perf_counter()
                encoded_foreground, foreground_jpeg = cv2.imencode(
                    ".jpg", foreground_overlay, [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
                if not encoded_foreground:
                    raise RuntimeError("failed to encode foreground occlusion overlay")
                foreground_debug_path = self._status_log.write_foreground_occlusion_jpeg(
                    self._frame_index, bytes(foreground_jpeg)
                )
                foreground_debug_io_ms = (
                    perf_counter() - foreground_debug_started
                ) * 1e3
            ros_publish_started = perf_counter()
            self._rgb_publisher.publish(create_rgb8_image(rgb, frame_id=frame.frame_id, stamp=rgb_message.header.stamp))
            if self._debug_images_enabled:
                self._foreground_overlay_publisher.publish(create_rgb8_image(
                    bgr_to_rgb8(foreground_overlay),
                    frame_id=frame.frame_id,
                    stamp=rgb_message.header.stamp,
                ))
            self._object_publisher.publish(create_colored_pointcloud2(joined_points, joined_colors, frame_id=args.fixed_frame, stamp=rgb_message.header.stamp))
            self._camera_layer_publisher.publish(create_colored_pointcloud2(
                joined_points[frontmost], joined_colors[frontmost],
                frame_id=args.fixed_frame, stamp=rgb_message.header.stamp,
            ))
            structural_aabbs = self._publish_workspace_structures(
                rgb_message.header.stamp
            )
            final_aabbs = (*active_aabbs, *structural_aabbs)
            relation_started = perf_counter()
            scene_graph, relation_diagnostics = build_spatial_relation_status(
                list(final_aabbs), spatial_relation_config,
                receptacle_capabilities=relation_capabilities,
            )
            scene_graph = apply_held_relation(scene_graph, held_object_id,
                holding_gate_config.gripper_node_id, float(holding_state.get("held_probability", 0)),
                self._holding_release_pending | ({holding_state['suspended_object_id']}
                    if holding_state.get('suspended_object_id') else set()))
            scene_graph_ms = (perf_counter() - relation_started) * 1e3
            self._aabb_publisher.publish(create_aabb_marker_array(
                final_aabbs,
                frame_id=args.fixed_frame,
                stamp=rgb_message.header.stamp,
            ))
            ros_publish_ms = (perf_counter() - ros_publish_started) * 1e3
            timing_ms = {
                "rgb_decode_ms": rgb_decode_ms,
                "frame_prepare_ms": frame_prepare_ms,
                "query_projection_ms": query_projection_ms,
                "perception_round_trip_ms": perception_round_trip_ms,
                "perception_client_round_trip_ms": perception.round_trip_ms,
                "perception_ipc_and_codec_ms": max(
                    0.0,
                    perception.round_trip_ms
                    - perception.server_stage_timings_ms.get("perception_total_ms", 0.0),
                ),
                "lift_and_registration_ms": lift_and_registration_ms,
                "geometry_preprocess_ms": geometry_preprocess_ms,
                **preprocess_timings,
                "observed_geometry_ms": observed_geometry_ms,
                "lifting_debug_io_ms": lifting_debug_io_ms,
                "missing_evidence_ms": missing_evidence_ms,
                "geometry_and_belief_ms": geometry_and_belief_ms,
                "projection_debug_overlay_ms": projection_debug_overlay_ms,
                "status_assembly_ms": status_assembly_ms,
                "output_cloud_prepare_ms": output_cloud_prepare_ms,
                "foreground_debug_io_ms": foreground_debug_io_ms,
                "ros_publish_ms": ros_publish_ms,
                "scene_graph_ms": scene_graph_ms,
                "empirical_ism_shadow_ms": 0.0,
                **perception.server_stage_timings_ms,
            }
            status_payload = {
                "startup_observation_buffer": self._startup_observation_buffer.status(),
                "startup_rgbd_buffer": self._startup_rgbd_buffer.status(),
                "scene_id": scene.scene_id,
                "scene_config_sha256": scene_config_sha256,
                "mapping_session_id": mapping_session_id,
                "perception_config_verified": True,
                "perception_phase": self._perception_phase,
                "perception_vocabulary": list(self._perception.vocabulary or ()),
                "detection_thresholds": {
                    "detector_box_threshold": perception.detector_box_threshold,
                    "registration_new_object_score": registration_config.minimum_new_object_score,
                },
                "object_absence_policy": object_depth_config.to_dict(),
                "frame_index": self._frame_index, "objects": statuses,
                "structures": self._structural_statuses(),
                "scene_graph": scene_graph,
                "scene_graph_diagnostics": relation_diagnostics,
                "geometry_timing_by_object": geometry_timing_by_object,
                "timestamp_s": frame.timestamp_s,
                "frame_stamp_ns": frame_stamp_ns,
                "review_rgb_jpeg": review_image_path,
                "projection_debug_jpeg": projection_overlay_path,
                "candidates": [snapshot.__dict__ | {"position_world_m": None if snapshot.position_world_m is None else snapshot.position_world_m.tolist()} for snapshot in update.candidates],
                "reassociation_hypotheses": [snapshot.__dict__ for snapshot in update.reassociation_hypotheses],
                "reactivated_object_ids": list(update.reactivated_object_ids),
                "reassociation_trajectory_diagnostics": [
                    snapshot.__dict__
                    for snapshot in update.reassociation_trajectory_diagnostics
                ],
                "association_measurements": [
                    measurement.to_dict()
                    for measurement in update.association_measurements
                ],
                # Visualization uses all detector classes, not only successfully
                # lifted movable observations accepted by registration.
                "detection_observations": [
                    {
                        "label": observation.label,
                        "bbox_xyxy": list(observation.box_xyxy),
                        "detector_score": float(observation.detector_score),
                    }
                    for observation in perception.observations
                ],
                "observations": [
                    {
                        "track_id": observation.track_id,
                        "label": observation.label,
                        "bbox_xyxy": observation.bbox_xyxy,
                        "detector_score": observation.detection_confidence,
                        "tracking_score": observation.tracking_confidence,
                        "depth_quality": observation.depth_quality,
                        "has_dino_feature": observation.dino_feature is not None,
                    }
                    for observation in registration_observations
                ],
                "mask_ownership": ownership_status,
                "workspace_calibration": self._workspace_status(),
                "input": "live_foundation_models",
                "robot_head_exclusion": {
                    "enabled": robot_head_config.enabled,
                    "ready": self._robot_head_exclusion.ready,
                    "calibration_complete": self._robot_head_exclusion.calibration_complete,
                    "masked_depth_pixels": robot_head_excluded_depth_pixels,
                    "model_rgb_masked_pixels": 0 if model_rgb_exclusion is None else int(np.count_nonzero(model_rgb_exclusion)),
                    "model_rgb_boundary_row": self._robot_head_exclusion.model_rgb_boundary_row(),
                    "debug_jpeg": self._robot_head_debug_jpeg,
                },
                "robot_body_occlusion": {
                    "enabled": robot_body_config.enabled,
                    "body_links": list(self._robot_body_occlusion.link_names),
                    "geometry_excluded_pixels": robot_body_geometry_excluded_pixels,
                },
                "foreground_occlusion": {
                    "reliability_exponent": foreground_occlusion_config.reliability_exponent,
                    "robot_mask_pixels": int(np.count_nonzero(robot_body_mask)),
                    "robot_raw_mask_pixels": int(np.count_nonzero(robot_raw_mask)),
                    "robot_effective_margin_pixels": int(np.count_nonzero(robot_margin)),
                    "human_raw_mask_pixels": int(np.count_nonzero(person_mask_raw)),
                    "human_protection_mask_pixels": int(np.count_nonzero(person_mask)),
                    "robot_human_overlap_pixels": int(np.count_nonzero(foreground_overlap)),
                    "receptacle_foreground_margin_px": args.receptacle_foreground_margin_px,
                    "fast_relocalization_response_gain": args.fast_relocalization_response_gain,
                    "container_height_calibration_observations": args.container_height_calibration_observations,
                    "container_height_margin_m": args.container_height_margin_m,
                    "person_mask_status": perception.person_mask_status,
                    "debug_jpeg": foreground_debug_path,
                },
                "empirical_ism_shadow": [],
                "holding_gate": self._holding_snapshot(),
                "pipeline": pipeline_diagnostics,
                "debug_images_enabled": self._debug_images_enabled,
                "debug_capture": dict(self._debug_capture_frame),
                "timings_ms": timing_ms,
                "processing_ms": (perf_counter() - started) * 1000.0,
            }
            status_payload["debug_events"] = self._record_object_debug_events(
                status_payload, bgr
            )
            status_io_started = perf_counter()
            self._add_readiness(status_payload)
            self._status_log.write(status_payload, detailed=self._debug_images_enabled or args.full_status_log)
            self._previous_status_io_ms = (perf_counter() - status_io_started) * 1e3
            self._publish_status(status_payload)
            if self._frame_index % 30 == 0:
                self.get_logger().info(
                    "timing_ms "
                    f"total={status_payload['processing_ms']:.1f} "
                    f"det={timing_ms.get('grounding_dino_ms', 0.0):.1f} "
                    f"masa={timing_ms.get('masa_ms', 0.0):.1f} "
                    f"sam={timing_ms.get('mobile_sam_ms', 0.0):.1f} "
                    f"dinov3={timing_ms.get('dinov3_total_ms', 0.0):.1f} "
                    f"map={geometry_and_belief_ms:.1f}"
                )
            self._frame_index += 1

    rclpy.init(args=None)
    node = LiveObjectBeliefNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
