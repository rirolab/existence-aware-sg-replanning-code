"""Shared RGB-D references, visibility gates and depth evidence runtime.

The common Gaussian model supplies fixed training parameters. This engine only
captures references and measures geometric evidence; it never fits
distribution parameters.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math
import numpy as np
from .depth_filter import ObjectDepthEvidence
from .depth_observation import measure_object_depth_visibility
from .object_anchor import ObjectAnchor, StableAnchorTracker
from .reference_snapshot import (
    MaskViewConfig,
    ReplayRGBReference,
    mask_view_gate,
    save_mask_rgb_reference,
    save_replay_reference,
    support_box,
    visible_support_cells,
)

# Gates that only mean "hidden behind a nearer surface".
OCCLUSION_GATE_REASONS = frozenset({
    "object_occluded", "insufficient_visible_fraction",
    "no_valid_unoccluded_depth", "no_valid_patches",
})


def normal_association_candidate(
    *,
    active_voxels,
    detector_score,
    minimum_detector_score=0.45,
    held,
    robot_overlap,
    human_overlap,
    valid_depth_pixels,
):
    """Eligibility for a trusted reference, independent of geometry fusion.

    Stability is checked by the anchor tracker; actual RGB-D support is checked
    by process_frame. These observations do not fit distribution parameters.
    """
    return active_voxels > 0 and reference_observation_candidate(
        detector_score=detector_score, minimum_detector_score=minimum_detector_score,
        held=held, robot_overlap=robot_overlap, human_overlap=human_overlap,
        valid_depth_pixels=valid_depth_pixels)


def reference_observation_candidate(*, detector_score, minimum_detector_score=0.45,
                                    held, robot_overlap, human_overlap, valid_depth_pixels):
    """RGB-D trust shared by pre-registration and normal map observations."""
    if held or valid_depth_pixels < 16:
        return False
    if not all(
        math.isfinite(x)
        for x in (detector_score, minimum_detector_score, robot_overlap, human_overlap)
    ):
        return False
    return (
        detector_score >= minimum_detector_score
        and robot_overlap == 0.0
        and human_overlap == 0.0
    )


@dataclass(frozen=True)
class InitialSnapshot(ReplayRGBReference):
    @property
    def voxel_count(self):
        return len(self.points_object)


class ReferenceRuntime:
    def __init__(
        self,
        *,
        config,
        scene,
        depth_config,
        directory,
        session_id,
        model_path,
        perception_client,
        minimum_detector_score=0.45,
    ):
        data = json.loads(Path(model_path).read_text())
        if data["model"] != self.model:
            raise ValueError("invalid existence likelihood model")
        self._configure_model(data)
        self.minimum_detector_score = float(minimum_detector_score)
        if (
            not math.isfinite(self.minimum_detector_score)
            or not 0 <= self.minimum_detector_score <= 1
        ):
            raise ValueError("invalid reference detector threshold")
        self.mode = "apply"
        self.config, self.session_id = config, session_id
        self.depth_config = replace(
            depth_config,
            maximum_occluded_fraction=1.0,
            minimum_visible_fraction=0.5,
            minimum_coverage=max(depth_config.minimum_coverage, 0.5),
            fit_status=self.fit_status,
            deletion_log_odds=self.policy["deletion_log_odds"],
        )
        self.base_depth = self.depth_config
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.client = perception_client
        self.visibility_policy = dict(
            source="saved_reference_depth_for_patches_map_for_depth",
            version=2,
            unknown="exclude",
            minimum_mask_visible_fraction=0.5,
            minimum_reference_coverage=self.depth_config.minimum_coverage,
        )
        self._fingerprint = hashlib.sha256(
            Path(model_path).read_bytes()
            + json.dumps(self.visibility_policy, sort_keys=True).encode()
        ).hexdigest()
        self._runtime_anchors = {}
        self._anchor_parameters = {}
        self._parameter_reference_timestamp = {}
        self._initial_items = {}
        self._initial_labels = set(c["label"] for c in scene["movable_classes"])
        self._voxel_sizes = {
            c["label"]: c.get("submap_voxel_size_m")
            or scene.get("default_submap_voxel_size_m")
            or 0.01
            for c in scene["movable_classes"]
        }
        self._initial_ids = set()
        self._initial_live_ids = set()
        self._structure_complete = False
        self._bindings = {}
        self._observation_anchors = {}
        self._current = {}
        self._last_frame = None
        self._feature_error = None
        self._moved = set()
        self._epoch = {}
        self._belief_initialized = set()
        self._last_evaluation = {}
        self._startup_ready = False

    @property
    def ready(self):
        # Structure READY is only a boundary for collecting the initial batch.
        # Every initial object must still capture a stable RGB-D reference.
        # Unregistered proposals are not scene objects. They may change track
        # IDs or disappear; only registered live objects require references.
        known_initial = bool(self._initial_live_ids) or not self._initial_labels
        registered = all(self._object_calibrated(k) for k in self._initial_live_ids)
        if self._structure_complete and known_initial and registered:
            self._startup_ready = True
        return self._startup_ready

    def status(self):
        return dict(
            enabled=True,
            mode=self.mode,
            state=(
                "READY"
                if self.ready
                else "BINDING" if self._structure_complete else "COLLECTING"
            ),
            ready=self.ready,
            reason=(
                "초기 물체 레퍼런스 준비 완료"
                if self.ready
                else "구조물·물체 신뢰 관측 병렬 수집 및 ID 연결 중"
            ),
            model=self.model,
            mapping_session_id=self.session_id,
            normal_condition="trusted_stationary_association_assumption",
            calibration_acceptance_policy="stationary_association_shared_rgbd_gate_not_soft_depth_reliability",
            geometry_fusion_required_for_calibration=False,
            ground_truth="unverified",
            objects=[
                dict(
                    object_id=k,
                    label=(
                        self._initial_items[k].label
                        if k in self._initial_items
                        else (
                            self._runtime_anchors[k].anchor.image.label
                            if self._runtime_anchors[k].anchor is not None
                            else None
                        )
                    ),
                    **self.anchor_status(k),
                )
                for k in self._runtime_anchors
                if (
                    not k.startswith("initial:")
                    or (
                        not self._structure_complete
                        and self._runtime_anchors[k].count > 0
                    )
                )
            ],
            reference_stable_observations=self.config.anchor_stable_frames,
            initial_pending_objects=[
                dict(
                    object_id=key,
                    reference_ready=False,
                )
                for key in sorted(self._initial_live_ids)
                if not self._object_calibrated(key)
            ],
            feature_error=self._feature_error,
            measurement_fingerprint=self._fingerprint,
            visibility_policy=self.visibility_policy,
            policy=self.policy,
            movement_policy="stable_map_or_last_trusted_observation_keep_parameters",
        )

    def close(self, timeout=5):
        return True

    def start(self, *args, **kwargs):
        self.finish_structure()

    def finish_structure(self):
        if self._structure_complete:
            return
        self._structure_complete = True
        # Include trusted detections whose stable anchor is not yet captured.
        # Otherwise a fast structural calibration could silently omit them.
        self._initial_ids = set(self._initial_items)
        for key in self._initial_ids:
            self._freeze(key)

    def _tracker(self, key):
        return self._runtime_anchors.setdefault(
            key,
            StableAnchorTracker(
                required_frames=self.config.anchor_stable_frames,
                maximum_step_m=self.config.anchor_maximum_step_m,
                minimum_mask_ratio=self.config.anchor_minimum_mask_ratio,
                retain_depth=True,
                maximum_missed_frames=self.config.anchor_maximum_missed_frames,
            ),
        )

    def _observe_anchor(self, item, frame, mask, frame_index, trusted, position):
        key = item.object_id
        tracker = self._tracker(key)
        old = tracker.anchor
        measured = None if position is None else np.asarray(position, dtype=float)
        if measured is not None and not np.isfinite(measured).all():
            measured = None
        pose = item.pose()[:3, 3]
        diagnostics = dict(
            observation_timestamp_s=frame.timestamp_s,
            trusted=bool(trusted),
            measured_position_world_m=None if measured is None else measured.tolist(),
            pose_position_world_m=pose.tolist(),
            measurement_pose_distance_m=(
                None if measured is None else float(np.linalg.norm(measured - pose))
            ),
            consecutive_position_step_m=(
                None
                if measured is None or tracker.last_position is None
                else float(np.linalg.norm(measured - tracker.last_position))
            ),
            consecutive_mask_ratio=(
                None
                if not tracker.last_mask_pixels
                else min(int(np.count_nonzero(mask)), tracker.last_mask_pixels)
                / max(int(np.count_nonzero(mask)), tracker.last_mask_pixels)
            ),
        )
        captured = tracker.observe(
            item, frame, mask, frame_index, trusted=trusted, measured_position=position
        )
        if captured:
            self._epoch[key] = self._epoch.get(key, 0) + 1
            if old is not None and key in self._anchor_parameters:
                # Keep fixed common parameters; movement is separately audited.
                self._moved.add(key)
                tracker.needs_calibration = False
                self._save(key)
            else:
                self._anchor_parameters.pop(key, None)
        elif key in self._anchor_parameters and tracker.anchor is not None:
            # A rejected measurement does not invalidate a trusted frozen
            # reference. Only an actual pose change or explicit refresh waits
            # for a new stable anchor; returning to the old pose clears the wait.
            tracker.needs_calibration = (
                tracker.refresh_requested
                or np.linalg.norm(item.pose()[:3, 3] - tracker.anchor.pose[:3, 3])
                > tracker.maximum_step_m
            )
        diagnostics.update(
            last_rejection=tracker.last_rejection,
            consecutive_stable_observations=tracker.count,
            required_stable_observations=tracker.required_frames,
            reference_refresh_pending=bool(tracker.needs_calibration),
            captured=bool(captured),
        )
        tracker.diagnostics = diagnostics
        self.log_posterior(
            dict(
                object_id=key,
                timestamp_s=frame.timestamp_s,
                diagnostic="anchor_stability_check",
                frame_index=frame_index,
                **diagnostics,
            )
        )
        return tracker

    def collect_initial(self, observations, frame, excluded, *, frame_index):
        if self._structure_complete:
            return
        observed = set()
        for obs in observations:
            if obs.label not in self._initial_labels:
                continue
            key = "initial:" + str(obs.track_id)
            observed.add(key)
            mask = np.asarray(obs.mask, bool)
            trusted = obs.detector_score >= self.minimum_detector_score and not np.any(
                mask & excluded
            )
            if not trusted:
                self._tracker(key).pause()
                continue
            lo, hi = self.depth_config.sensor_depth_range_m
            valid = (
                mask
                & np.isfinite(frame.depth_m)
                & (frame.depth_m >= lo)
                & (frame.depth_m <= hi)
                & ~excluded
            )
            yy, xx = np.where(valid)
            if len(xx) < 16 or valid.sum() / max(mask.sum(), 1) < 0.5:
                self._tracker(key).pause()
                continue
            z = frame.depth_m[yy, xx]
            camera = np.column_stack(
                (
                    (xx - frame.intrinsics.cx) * z / frame.intrinsics.fx,
                    (yy - frame.intrinsics.cy) * z / frame.intrinsics.fy,
                    z,
                )
            )
            world = camera @ frame.pose.rotation.T + frame.pose.translation
            center = np.median(world, axis=0)
            pose = np.eye(4)
            pose[:3, 3] = center
            # One surface representative per spatial cell, rather than all pixels.
            _, ix = np.unique(
                np.floor(world / self._voxel_sizes[obs.label]).astype(np.int64),
                axis=0,
                return_index=True,
            )
            snap = InitialSnapshot(
                key, obs.label, world[ix] - center, frame.rgb[yy[ix], xx[ix]], pose
            )
            item = SimpleNamespace(
                object_id=key,
                label=obs.label,
                last_track_id=obs.track_id,
                pose=lambda p=pose: p,
                submap=SimpleNamespace(snapshot=lambda s=snap: s),
                retired=False,
            )
            self._initial_items[key] = item
            self._observe_anchor(
                item, frame, mask, frame_index, trusted, center
            )
        for key in self._initial_items:
            if key not in observed:
                self._tracker(key).miss()
        self.process_frame(frame, excluded, frame_index=frame_index)

    def observe_associated(
        self, item, frame, mask, excluded, *, frame_index, trusted, measured_position
    ):
        self._observe_anchor(
            item, frame, mask, frame_index, trusted, measured_position
        )
        if trusted and item.object_id in self._anchor_parameters:
            self._remember_observation(item, frame, mask, excluded, frame_index)

    def _remember_observation(self, item, frame, mask, excluded, frame_index):
        """Keep a measured surface paired with its own RGB, without pose lag.

        Association trust is an operational assumption, not proof of identity.
        This fallback is used only while a stable moved-map anchor is pending.
        """
        key = item.object_id
        previous = self._observation_anchors.get(key)
        if previous is not None and frame.timestamp_s <= previous.timestamp_s:
            return
        mask = np.asarray(mask, bool)
        lo, hi = self.depth_config.sensor_depth_range_m
        valid = (
            mask
            & ~excluded
            & np.isfinite(frame.depth_m)
            & (frame.depth_m >= lo)
            & (frame.depth_m <= hi)
        )
        yy, xx = np.where(valid)
        if len(xx) < 16 or len(xx) / max(int(mask.sum()), 1) < 0.5:
            return
        z = frame.depth_m[yy, xx]
        camera = np.column_stack(
            (
                (xx - frame.intrinsics.cx) * z / frame.intrinsics.fx,
                (yy - frame.intrinsics.cy) * z / frame.intrinsics.fy,
                z,
            )
        )
        world = camera @ frame.pose.rotation.T + frame.pose.translation
        center = np.median(world, axis=0)
        pose = np.eye(4)
        pose[:3, 3] = center
        _, ix = np.unique(
            np.floor(world / self._voxel_sizes[item.label]).astype(np.int64),
            axis=0,
            return_index=True,
        )
        snapshot = InitialSnapshot(
            key, item.label, world[ix] - center, frame.rgb[yy[ix], xx[ix]], pose
        )
        measured_item = SimpleNamespace(
            object_id=key,
            label=item.label,
            last_track_id=item.last_track_id,
            pose=lambda: pose,
            submap=SimpleNamespace(snapshot=lambda: snapshot),
        )
        self._observation_anchors[key] = ObjectAnchor.capture(
            measured_item, frame, mask & ~excluded, frame_index, retain_depth=True
        )

    def _comparison_anchor(self, key):
        tracker = self._runtime_anchors.get(key)
        if tracker is None:
            return None
        if tracker.needs_calibration and key in self._anchor_parameters:
            fallback = self._observation_anchors.get(key)
            if fallback is not None and (
                tracker.anchor is None
                or fallback.timestamp_s > tracker.anchor.timestamp_s
            ):
                return fallback
            return None
        return tracker.anchor

    def _save(self, key):
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        anchor = self.runtime_anchor(key)
        save_replay_reference(
            self.directory / (digest + "_depth.npz"), anchor.snapshot, anchor.pose
        )
        save_mask_rgb_reference(self.directory / (digest + "_mask.npz"), anchor.image)
        data = dict(
            object_id=key,
            mapping_session_id=self.session_id,
            measurement_fingerprint=self._fingerprint,
            visibility_policy=self.visibility_policy,
            reference_timestamp_s=anchor.timestamp_s,
            parameter_reference_timestamp_s=self._parameter_reference_timestamp.get(
                key
            ),
            parameters_reused_after_movement=key in self._moved,
            epoch=self._epoch.get(key, 0),
            parameters={
                c: p.to_dict() for c, p in self._anchor_parameters[key].items()
            },
            parameter_source="pooled_training_mle",
            object_calibration=False,
            reference_condition="trusted_stationary_assumption",
            ground_truth="unverified",
            policy=self.policy,
        )
        path = self.directory / (digest + "_parameters.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        tmp.replace(path)

    def process_frame(
        self, frame, excluded, *, frame_index, objects=None, observations=None
    ):
        if objects is not None:
            for key in list(self._runtime_anchors):
                if key in objects and objects[key].retired:
                    self.reset_runtime_reference(key)
        observed = (
            None
            if observations is None
            else {(o.track_id, o.label) for o in observations}
        )
        self._current = {}
        self._last_frame = frame.timestamp_s
        for key, tracker in list(self._runtime_anchors.items()):
            # A reference-ready object detected in this frame is protected by
            # association; only missing objects query their frozen region.
            if (
                observed is not None
                and objects is not None
                and key in objects
                and key in self._anchor_parameters
                and key not in self._moved
                and (objects[key].last_track_id, objects[key].label) in observed
            ):
                continue
            anchor = self._comparison_anchor(key)
            if anchor is None or frame.timestamp_s <= anchor.timestamp_s:
                continue
            depth_measurement = measure_object_depth_visibility(
                anchor.snapshot,
                frame,
                T_world_object=anchor.pose,
                exclusion_mask=excluded,
                config=self.depth_config,
            )
            d = depth_measurement.observation
            reason = mask_view_gate(anchor.image, frame, MaskViewConfig())
            ref = anchor.image.frame
            # Dense paired RGB-D support decides which reference-mask pixels
            # are visible. Sparse voxel projections remain the depth measurement.
            base = np.asarray(anchor.image.mask, dtype=bool)
            lo, hi = self.depth_config.sensor_depth_range_m
            reference_depth = getattr(ref, "depth_m", None)
            if reference_depth is None:
                sensor_valid = np.zeros_like(base)
                occluded = np.zeros_like(base)
                reason = "reference_depth_unavailable"
            else:
                sensor_valid = (
                    base
                    & np.isfinite(reference_depth)
                    & (reference_depth >= lo)
                    & (reference_depth <= hi)
                    & np.isfinite(frame.depth_m)
                    & (frame.depth_m >= lo)
                    & (frame.depth_m <= hi)
                )
                occluded = sensor_valid & (
                    reference_depth - frame.depth_m
                    >= self.depth_config.occlusion_threshold_m
                )
            valid = sensor_valid & ~occluded & ~excluded
            n = int(valid.sum())
            total = int(base.sum())
            if reason == "valid" and (
                n < 16
                or n / max(total, 1)
                < self.visibility_policy["minimum_mask_visible_fraction"]
            ):
                reason = "insufficient_visible_fraction"
            if d.gate_reason != "updated":
                reason = d.gate_reason
            if reason == "valid" and not visible_support_cells(valid, support_box(base)).any():
                reason = "no_valid_patches"
            visibility = dict(
                object_id=key,
                gate_reason=reason,
                reference_pixel_count=total,
                visible_pixel_count=n,
                visible_fraction=n / max(total, 1),
                visibility_source="saved_reference_depth",
                projected_pixel_count=int(
                    np.count_nonzero(base & depth_measurement.projected_mask)
                ),
                occluded_pixel_count=int(np.count_nonzero(occluded)),
                excluded_pixel_count=int(np.count_nonzero(base & excluded)),
                unknown_pixel_count=int(np.count_nonzero(base & ~sensor_valid)),
                reference_epoch=self._epoch.get(key, 0),
                comparison_reference_timestamp_s=anchor.timestamp_s,
                comparison_reference_source=(
                    "last_trusted_observation"
                    if anchor is self._observation_anchors.get(key)
                    else "stable_map"
                ),
                timestamp_s=frame.timestamp_s,
            )
            dp = dr = None
            gd = 0.0
            params = self._anchor_parameters.get(key)
            if reason == "valid" and params:
                # Geometric score: log p(depth residual | present) minus
                # log p(depth residual | removed), uniform over the support.
                dp = params["depth"].logpdf(d.residual_median_m)
                dr = -math.log(self.removed_support_width_m)
                gd = dp - dr
            elif (
                params
                and reason in OCCLUSION_GATE_REASONS
                and visibility["projected_pixel_count"] > 0
                and (visibility["occluded_pixel_count"] > 0 or d.occluded_pixel_count > 0)
            ):
                # An in-view object hidden behind a nearer surface counts as
                # unseen, i.e. one frame of the strongest per-frame absence
                # evidence.
                visibility["occlusion_gate_reason"] = reason
                reason = visibility["gate_reason"] = "valid"
                d = replace(d, gate_reason="updated")
                gd = float(self.policy["minimum_combined_evidence_nats"])
            if reason != "valid":
                d = replace(d, gate_reason=reason)
            de = ObjectDepthEvidence(
                **d.to_dict(),
                log_likelihood_persisted=dp,
                log_likelihood_removed=dr,
                log_odds_evidence=gd,
            )
            self._current[key] = (de, visibility)
            if key in self._moved:
                self.log_posterior(
                    dict(
                        object_id=key,
                        timestamp_s=frame.timestamp_s,
                        diagnostic="moved_reference_parameter_check",
                        depth_g=gd,
                        visibility=visibility,
                    )
                )

    def bind_registered(self, objects):
        if self._structure_complete and not self._startup_ready:
            self._initial_live_ids = {
                k for k, item in objects.items() if not item.retired
            }
        for initial in self._initial_ids:
            if initial in self._bindings:
                continue
            anchor = self.runtime_anchor(initial)
            source = self._initial_items[initial]
            label = source.label if anchor is None else anchor.image.label
            position = source.pose()[:3, 3] if anchor is None else anchor.pose[:3, 3]
            matches = [
                k
                for k, item in objects.items()
                if not item.retired
                and item.label == label
                and np.linalg.norm(item.pose()[:3, 3] - position)
                <= self.config.binding_max_distance_m
                and k not in self._bindings.values()
            ]
            if len(matches) != 1:
                continue
            key = matches[0]
            # Provisional reference wins; discard any separately captured runtime reference.
            self.reset_runtime_reference(key)
            tracker = self._runtime_anchors.pop(initial)
            if anchor is not None:
                tracker.anchor = replace(
                    anchor,
                    snapshot=replace(anchor.snapshot, object_id=key),
                    image=replace(anchor.image, object_id=key),
                )
            else:
                tracker.pause()
            self._runtime_anchors[key] = tracker
            for mapping in (
                self._anchor_parameters,
                self._epoch,
                self._parameter_reference_timestamp,
            ):
                if initial in mapping:
                    mapping[key] = mapping.pop(initial)
            self._bindings[initial] = key
            self._current.pop(initial, None)
            if key in self._anchor_parameters:
                self._save(key)

    def initialize_belief(self, key, registrar):
        if key not in self._anchor_parameters or key in self._belief_initialized:
            return
        initial = self.policy["initial_log_odds"]
        current = registrar.registered_object(key).existence_log_odds
        registrar.apply_object_depth_evidence(
            key, log_odds_evidence=initial - current
        )
        self._belief_initialized.add(key)

    def runtime_anchor(self, key):
        t = self._runtime_anchors.get(key)
        return None if t is None else t.anchor

    def runtime_depth_config(self, key):
        return self.depth_config

    def anchor_status(self, key):
        t = self._runtime_anchors.get(key)
        comparison = self._comparison_anchor(key)
        return dict(
            comparison_reference_source=(
                None
                if comparison is None
                else (
                    "last_trusted_observation"
                    if comparison is self._observation_anchors.get(key)
                    else "stable_map"
                )
            ),
            comparison_reference_timestamp_s=(
                None if comparison is None else comparison.timestamp_s
            ),
            reference_policy=self.reference_policy,
            anchor_calibrated=key in self._anchor_parameters,
            reference_timestamp_s=(
                None if t is None or t.anchor is None else t.anchor.timestamp_s
            ),
            fit_status=(
                self.fit_status
                if key in self._anchor_parameters
                else "reference_pending"
            ),
            moved_reference=key in self._moved,
            reference_epoch=self._epoch.get(key, 0),
            anchor_stability_diagnostics=(
                None if t is None else getattr(t, "diagnostics", None)
            ),
        )

    def pause_anchor(self, key, *, refresh_on_return=True):
        t = self._runtime_anchors.get(key)
        if t:
            t.pause()  # Missing frames alone do not replace the trusted reference.

    def miss_anchor(self, key):
        """No detection this frame: a short gap keeps stability (see miss)."""
        t = self._runtime_anchors.get(key)
        if t:
            t.miss()

    def reset_runtime_reference(self, key):
        for m in (
            self._runtime_anchors,
            self._observation_anchors,
            self._anchor_parameters,
            self._current,
            self._last_evaluation,
            self._parameter_reference_timestamp,
        ):
            m.pop(key, None)
        self._moved.discard(key)
        self._belief_initialized.discard(key)

    def evaluate(self, item, frame, excluded, *, objects=None):
        if (
            frame.timestamp_s != self._last_frame
            or item.object_id not in self._anchor_parameters
        ):
            return None
        anchor = self._comparison_anchor(item.object_id)
        if anchor is None:
            return None
        if frame.timestamp_s <= self._last_evaluation.get(item.object_id, -math.inf):
            return None
        result = self._current.get(item.object_id)
        if (
            result is not None
            and result[1].get("comparison_reference_timestamp_s")
            != anchor.timestamp_s
        ):
            return (
                None  # Associated processing changed reference after this measurement.
            )
        if result is not None:
            self._last_evaluation[item.object_id] = frame.timestamp_s
        return result

    def log_posterior(self, value):
        with (self.directory / "posterior.jsonl").open("a") as f:
            f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
