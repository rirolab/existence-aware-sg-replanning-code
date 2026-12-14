"""Per-run persistence for live object-belief status messages."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any
from uuid import uuid4

import numpy as np


def minimal_status_record(status: dict[str, Any]) -> dict[str, Any]:
    """Disk-only summary; never mutate the complete live ROS/web payload."""
    def pick(value, keys):
        return {key: value[key] for key in keys if key in value}

    result = pick(status, (
        "scene_id", "scene_config_sha256", "mapping_session_id", "frame_index",
        "timestamp_s", "frame_stamp_ns", "input", "perception_phase",
        "debug_images_enabled", "debug_capture", "processing_ms", "timings_ms",
        "pipeline", "detection_thresholds", "object_absence_policy", "startup_observation_buffer", "startup_rgbd_buffer", "object_calibration", "task_readiness", "debug_events",
    ))
    result.update(log_detail="minimal", log_schema_version=1)
    result["objects"] = [pick(item, (
        "object_id", "label", "observed", "scene_graph_active", "geometry_lifecycle", "comparison_reference_ready",
        "position_world_m", "local_active_voxel_count", "geometry_updated",
        "geometry_update_reason", "existence_probability", "existence_log_odds",
        "geometry_recovery",
        "existence_log_odds_delta", "positive_detection_evidence",
        "negative_existence_evidence", "empirical_object_log_odds_evidence",
        "current_detection_confidence", "occlusion_probability",
        "foreground_occlusion_probability", "valid_depth_fraction",
        "empirical_valid_voxel_coverage", "empirical_object_evidence_gated",
        "unassociated_voxel_evaluation", "empirical_voxel_update", "object_depth_belief",
    )) for item in status.get("objects", ())]
    result["scene_graph"] = [pick(edge, ("child", "parent", "relation", "score", "level"))
                             for edge in status.get("scene_graph", ())]
    gate = status.get("holding_gate", {})
    result["holding_gate"] = pick(gate, (
        "enabled", "state", "motion_state", "motion_event", "active_event_id",
        "held_object_id", "held_object_label", "held_probability",
        "anything_held_probability", "selected_object_id", "confirmed_object_id",
        "suspended_object_id", "release_settled_object_id", "pose_update_gate_open",
        "confirmation_margin", "joint_age_ms", "joint_observation_fresh",
    ))
    # Keep scalar readiness/failure reasons, not calibration masks/diagnostics.
    result["workspace_calibration"] = {
        key: value for key, value in status.get("workspace_calibration", {}).items()
        if value is None or isinstance(value, (str, bool, int, float))
    }
    return result


class StatusRunLogger:
    """Write one JSON status object per processed frame into a fresh run folder."""

    def __init__(
        self,
        output_root: str | Path,
        *,
        scene_config: str | Path,
        registration_config: str | Path,
        workspace_config: str | Path | None = None,
        spatial_relation_config: str | Path | None = None,
        instance_depth_config: str | Path | None = None,
        robot_body_config: str | Path | None = None,
        foreground_occlusion_config: str | Path | None = None,
        empirical_ism_shadow_table: str | Path | None = None,
        unassociated_likelihood_source: str | Path | None = None,
        empirical_ism_apply_label: str | None = None,
        empirical_ism_apply_labels: set[str] | frozenset[str] | None = None,
        object_existence_config: str | Path | None = None,
        object_reference_config: str | Path | None = None,
        startup_observation_buffer_config: dict | None = None,
        startup_rgbd_buffer_config: dict | None = None,
    ) -> None:
        root = Path(output_root).expanduser().resolve()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = root / f"run_{timestamp}_{uuid4().hex[:8]}"
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self._frames_dir = self.run_dir / "frames"
        self._frames_dir.mkdir()
        self._projection_debug_dir = self.run_dir / "projection_debug"
        self._projection_debug_dir.mkdir()
        self._lifting_debug_dir = self.run_dir / "lifting_debug"
        self._lifting_debug_dir.mkdir()
        self._robot_head_debug_dir = self.run_dir / "robot_head_debug"
        self._robot_head_debug_dir.mkdir()
        self._workspace_debug_dir = self.run_dir / "workspace_calibration"
        self._workspace_debug_dir.mkdir()
        self._foreground_occlusion_debug_dir = self.run_dir / "foreground_occlusion"
        self._foreground_occlusion_debug_dir.mkdir()
        self._events_dir = self.run_dir / "events"
        self._events_dir.mkdir()
        self._snapshots_dir = self.run_dir / "snapshots"
        self._snapshots_dir.mkdir()
        self._empirical_ism_audit_dir = self.run_dir / "empirical_ism_audit"
        self._empirical_ism_audit_dir.mkdir()
        self._logs_dir = self.run_dir / "logs"
        self._logs_dir.mkdir()
        scene_path = Path(scene_config).expanduser().resolve()
        registration_path = Path(registration_config).expanduser().resolve()
        shutil.copy2(scene_path, self.run_dir / scene_path.name)
        shutil.copy2(registration_path, self.run_dir / registration_path.name)
        workspace_path = None if workspace_config is None else Path(workspace_config).expanduser().resolve()
        if workspace_path is not None:
            shutil.copy2(workspace_path, self.run_dir / workspace_path.name)
        spatial_relation_path = (
            None if spatial_relation_config is None
            else Path(spatial_relation_config).expanduser().resolve()
        )
        if spatial_relation_path is not None:
            shutil.copy2(
                spatial_relation_path, self.run_dir / spatial_relation_path.name
            )
        instance_depth_path = None if instance_depth_config is None else Path(instance_depth_config).expanduser().resolve()
        if instance_depth_path is not None:
            shutil.copy2(instance_depth_path, self.run_dir / instance_depth_path.name)
        robot_body_path = None if robot_body_config is None else Path(robot_body_config).expanduser().resolve()
        if robot_body_path is not None:
            shutil.copy2(robot_body_path, self.run_dir / robot_body_path.name)
        foreground_occlusion_path = (
            None if foreground_occlusion_config is None
            else Path(foreground_occlusion_config).expanduser().resolve()
        )
        if foreground_occlusion_path is not None:
            shutil.copy2(
                foreground_occlusion_path,
                self.run_dir / foreground_occlusion_path.name,
            )
        likelihood_source = (
            unassociated_likelihood_source
            if unassociated_likelihood_source is not None
            else empirical_ism_shadow_table
        )
        empirical_table_path = (
            None if likelihood_source is None
            else Path(likelihood_source).expanduser().resolve()
        )
        if empirical_table_path is not None:
            shutil.copy2(empirical_table_path, self.run_dir / empirical_table_path.name)
        existence_files = {}
        for name, source in (("object_existence.json", object_existence_config),
                             ("object_reference.json", object_reference_config)):
            if source is not None:
                shutil.copy2(Path(source), self.run_dir / name)
                existence_files[name] = str(Path(source).resolve())
        metadata = {
            "startup_observation_buffer": startup_observation_buffer_config,
            "startup_rgbd_buffer": startup_rgbd_buffer_config,
            "existence_files": existence_files,
            "schema_version": 2,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "scene_config": scene_path.name,
            "registration_config": registration_path.name,
            "workspace_config": None if workspace_path is None else workspace_path.name,
            "spatial_relation_config": (
                None if spatial_relation_path is None
                else spatial_relation_path.name
            ),
            "instance_depth_config": None if instance_depth_path is None else instance_depth_path.name,
            "robot_body_config": None if robot_body_path is None else robot_body_path.name,
            "foreground_occlusion_config": (
                None if foreground_occlusion_path is None
                else foreground_occlusion_path.name
            ),
            "empirical_ism_shadow_table": (
                None if empirical_table_path is None else empirical_table_path.name
            ),
            "unassociated_likelihood_source": (
                None if empirical_table_path is None else empirical_table_path.name
            ),
            "empirical_ism_shadow_file": (
                None if empirical_table_path is None else "empirical_ism_shadow.jsonl"
            ),
            "empirical_ism_apply_label": empirical_ism_apply_label,
            "empirical_ism_apply_labels": sorted(empirical_ism_apply_labels or ()),
            "empirical_ism_voxel_audit_dir": (
                None
                if not empirical_ism_apply_labels and empirical_ism_apply_label is None
                else "empirical_ism_audit"
            ),
            "status_file": "status.jsonl",
            "logging_policy": "OFF: minimal status and events, no images; ON: full status, CSV and detailed artifacts",
            "event_file": "events.jsonl",
            "object_timeseries_file": "objects.csv",
            "git": self._git_metadata(),
            "environment": {
                key: value
                for key, value in sorted(os.environ.items())
                if key.startswith("PVSG_")
            },
        }
        (self.run_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self._stream = (self.run_dir / "status.jsonl").open(
            "a", encoding="utf-8", buffering=1
        )
        self._event_stream = (self.run_dir / "events.jsonl").open(
            "a", encoding="utf-8", buffering=1
        )
        self._object_stream = (self.run_dir / "objects.csv").open(
            "w", encoding="utf-8", newline=""
        )
        self._object_writer = csv.DictWriter(
            self._object_stream,
            fieldnames=(
                "frame_index", "timestamp_s", "object_id", "label",
                "existence_probability", "existence_log_odds",
                "existence_prior_probability", "existence_prior_log_odds",
                "existence_log_odds_delta", "positive_detection_evidence",
                "current_detection_confidence",
                "observed", "tracker_track_id",
                "position_world_m", "local_active_voxel_count",
                "geometry_updated", "geometry_update_reason",
                "direct_motion_evidence", "old_projection_overlap",
                "raw_old_projection_overlap", "effective_direct_motion_evidence",
                "last_reliable_bbox_xyxy", "current_bbox_xyxy",
                "bbox_reference_update_weight",
                "bbox_center_displacement_ratio", "bbox_scale_change",
                "bbox_motion_probability", "motion_consistency_probability",
                "pose_weight_before_2d_motion_consistency",
                "pose_weight_after_2d_motion_consistency",
                "robot_body_overlap_ratio", "human_overlap_ratio",
                "depth_occlusion_probability", "foreground_occlusion_probability",
                "reliable_observation_probability",
                "visibility_probability", "field_of_view_fraction",
                "valid_depth_fraction", "mean_empty_probability",
                "occlusion_probability",
                "empty_space_probability", "negative_existence_evidence",
                "empirical_object_log_odds_evidence",
                "negative_depth_evidence",
                "reassociation_probability",
            ),
        )
        self._object_writer.writeheader()
        self._empirical_ism_shadow_stream = (
            None if empirical_table_path is None
            else (self.run_dir / "empirical_ism_shadow.jsonl").open(
                "a", encoding="utf-8", buffering=1
            )
        )
        self._events: list[dict[str, Any]] = []
        self._write_run_pointer()

    def _write_run_pointer(self) -> None:
        state_dir = os.environ.get("PVSG_SERVICE_STATE_DIR")
        if not state_dir:
            return
        target = Path(state_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        (target / "current_run_dir").write_text(
            str(self.run_dir) + "\n", encoding="utf-8"
        )

    @staticmethod
    def _git_metadata() -> dict[str, object]:
        package_dir = Path(__file__).resolve().parents[3]

        def run_git(*arguments: str) -> str | None:
            try:
                result = subprocess.run(
                    ("git", *arguments), cwd=package_dir, check=False,
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
            except OSError:
                return None
            return result.stdout.strip() if result.returncode == 0 else None

        return {
            "commit": run_git("rev-parse", "HEAD"),
            "branch": run_git("branch", "--show-current"),
            "dirty": bool(run_git("status", "--porcelain")),
            "diff_stat": run_git("diff", "--stat"),
        }

    def write(self, status: dict[str, object], *, detailed: bool = True) -> None:
        if not detailed:
            self._stream.write(json.dumps(minimal_status_record(status), ensure_ascii=False) + "\n")
            return
        self._stream.write(json.dumps(status, ensure_ascii=False) + "\n")
        frame_index = status.get("frame_index")
        timestamp_s = status.get("timestamp_s")
        for item in status.get("objects", ()):  # type: ignore[union-attr]
            if not isinstance(item, dict):
                continue
            row = {
                "frame_index": frame_index,
                "timestamp_s": timestamp_s,
                **{
                    key: item.get(key)
                    for key in self._object_writer.fieldnames
                    if key not in {"frame_index", "timestamp_s"}
                },
            }
            row["position_world_m"] = json.dumps(
                row["position_world_m"], ensure_ascii=False
            )
            row["last_reliable_bbox_xyxy"] = json.dumps(
                row["last_reliable_bbox_xyxy"], ensure_ascii=False
            )
            row["current_bbox_xyxy"] = json.dumps(
                row["current_bbox_xyxy"], ensure_ascii=False
            )
            self._object_writer.writerow(row)
        self._object_stream.flush()

    def write_event(self, event: dict[str, object]) -> None:
        """Persist a rare object-level state transition for human review."""

        payload = dict(event)
        self._event_stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._events.append(payload)

    def write_empirical_ism_shadow(self, record: dict[str, object]) -> None:
        """Persist read-only fitted-ISM summaries once per processed frame."""
        if self._empirical_ism_shadow_stream is not None:
            self._empirical_ism_shadow_stream.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    def write_empirical_ism_voxel_audit(
        self,
        *,
        frame_index: int,
        timestamp_s: float | None,
        evaluation: Any,
        association_protected: bool,
        observed: bool,
        empirical_applied: bool,
        existence_log_odds_before: float | None,
        existence_log_odds_after: float,
        enabled: bool = True,
    ) -> str | None:
        """Save one label-selected frame's individual ISM voxel evidence.

        This is analysis-only persistence.  The caller decides whether the
        evaluated evidence is applied to the live belief.
        """
        if not enabled:
            return None
        safe_id = "".join(
            character if character.isalnum() or character in "_-" else "_"
            for character in str(evaluation.object_id)
        )
        target_dir = self._empirical_ism_audit_dir / safe_id
        target_dir.mkdir(exist_ok=True)
        relative = Path("empirical_ism_audit") / safe_id / (
            f"frame_{int(frame_index):06d}.npz"
        )
        np.savez_compressed(
            self.run_dir / relative,
            schema_version=np.asarray(1, dtype=np.int16),
            frame_index=np.asarray(frame_index, dtype=np.int64),
            timestamp_s=np.asarray(
                np.nan if timestamp_s is None else timestamp_s, dtype=np.float64
            ),
            object_id=np.asarray(str(evaluation.object_id)),
            label=np.asarray(str(evaluation.label)),
            association_protected=np.asarray(association_protected, dtype=bool),
            observed=np.asarray(observed, dtype=bool),
            empirical_applied=np.asarray(empirical_applied, dtype=bool),
            existence_log_odds_before=np.asarray(
                np.nan if existence_log_odds_before is None
                else existence_log_odds_before,
                dtype=np.float32,
            ),
            existence_log_odds_after=np.asarray(
                existence_log_odds_after, dtype=np.float32
            ),
            stored_voxel_count=np.asarray(evaluation.stored_voxel_count, dtype=np.int64),
            in_view_voxel_count=np.asarray(evaluation.in_view_voxel_count, dtype=np.int64),
            self_occluded_voxel_count=np.asarray(
                evaluation.self_occluded_voxel_count, dtype=np.int64
            ),
            voxel_indices_object=np.asarray(evaluation.voxel_indices_object),
            pixels_uv=np.asarray(evaluation.pixels_uv),
            residual_m=np.asarray(evaluation.residual_m),
            color_residual=np.asarray(evaluation.color_residual),
            states=np.asarray([state.value for state in evaluation.states]),
            g_log_odds=np.asarray(evaluation.g_log_odds),
        )
        return str(relative)

    def write_object_snapshot(
        self,
        *,
        object_id: str,
        frame_index: int,
        event_type: str,
        snapshot: Any,
        T_world_object: np.ndarray,
    ) -> dict[str, str]:
        """Save one immutable event-time object voxel snapshot as NPZ and PLY."""

        safe_id = "".join(
            character if character.isalnum() or character in "_-" else "_"
            for character in str(object_id)
        )
        stem = f"frame_{int(frame_index):06d}_{event_type}"
        target_dir = self._snapshots_dir / safe_id
        target_dir.mkdir(parents=True, exist_ok=True)
        npz_path = target_dir / f"{stem}.npz"
        temporary = npz_path.with_name(f".{npz_path.name}.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                schema_version=np.int64(3),
                object_id=np.asarray(str(snapshot.object_id)),
                label=np.asarray(str(snapshot.label)),
                voxel_size_m=np.float64(snapshot.voxel_size_m),
                T_world_object=np.asarray(T_world_object, dtype=np.float64),
                voxel_indices_object=np.asarray(snapshot.voxel_indices_object),
                point_counts=np.asarray(snapshot.point_counts),
                observation_counts=np.asarray(snapshot.observation_counts),
                reference_colors_rgb=np.asarray(snapshot.reference_colors_rgb),
                reference_points_object=np.asarray(snapshot.reference_points_object),
                last_observed_sequences=np.asarray(snapshot.last_observed_sequences),
                voxel_occupancy_log_odds=np.asarray(
                    snapshot.voxel_occupancy_log_odds
                ),
            )
        os.replace(temporary, npz_path)

        ply_path = target_dir / f"{stem}.ply"
        points = snapshot.points_world(np.asarray(T_world_object, dtype=np.float64))
        colors = np.asarray(snapshot.reference_colors_rgb, dtype=np.uint8)
        with ply_path.open("w", encoding="ascii") as stream:
            stream.write(
                "ply\nformat ascii 1.0\n"
                f"element vertex {len(points)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "end_header\n"
            )
            for point, color in zip(points, colors):
                stream.write(
                    f"{float(point[0]):.6f} {float(point[1]):.6f} {float(point[2]):.6f} "
                    f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
                )
        return {
            "npz": str(npz_path.relative_to(self.run_dir)),
            "ply": str(ply_path.relative_to(self.run_dir)),
        }

    def write_rgb_jpeg(self, frame_index: int, image_bytes: bytes) -> str:
        """Store one review-sized RGB image and return its run-relative path."""

        relative = Path("frames") / f"frame_{int(frame_index):06d}.jpg"
        (self.run_dir / relative).write_bytes(image_bytes)
        return str(relative)

    def write_projection_debug_jpeg(self, frame_index: int, image_bytes: bytes) -> str:
        """Store RGB annotated with each saved object's projected depth rays."""

        relative = Path("projection_debug") / f"frame_{int(frame_index):06d}.jpg"
        (self.run_dir / relative).write_bytes(image_bytes)
        return str(relative)

    def write_lifting_debug_jpeg(
        self, object_id: str, frame_index: int, image_bytes: bytes
    ) -> str:
        """Store one object-specific mask-to-voxel diagnostic image."""

        safe_id = "".join(
            character if character.isalnum() or character in "_-" else "_"
            for character in str(object_id)
        )
        relative = Path("lifting_debug") / safe_id / f"frame_{int(frame_index):06d}.jpg"
        target = self.run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(image_bytes)
        return str(relative)

    def write_robot_head_debug_jpeg(self, frame_index: int, image_bytes: bytes) -> str:
        """Store the one startup image used to inspect the head cutoff."""

        relative = Path("robot_head_debug") / f"frame_{int(frame_index):06d}.jpg"
        (self.run_dir / relative).write_bytes(image_bytes)
        return str(relative)

    def write_workspace_debug_jpeg(self, frame_index: int, image_bytes: bytes) -> str:
        """Store one startup countertop/sink calibration overlay."""

        relative = Path("workspace_calibration") / f"frame_{int(frame_index):06d}.jpg"
        (self.run_dir / relative).write_bytes(image_bytes)
        return str(relative)

    def write_foreground_occlusion_jpeg(self, frame_index: int, image_bytes: bytes) -> str:
        """Store the robot/person foreground masks aligned to the RGB frame."""

        relative = Path("foreground_occlusion") / f"frame_{int(frame_index):06d}.jpg"
        (self.run_dir / relative).write_bytes(image_bytes)
        return str(relative)

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.close()
        if not self._event_stream.closed:
            self._event_stream.close()
        if not self._object_stream.closed:
            self._object_stream.close()
        if (
            self._empirical_ism_shadow_stream is not None
            and not self._empirical_ism_shadow_stream.closed
        ):
            self._empirical_ism_shadow_stream.close()
        self._copy_service_logs()
        self._write_summary_and_report()
        state_dir = os.environ.get("PVSG_SERVICE_STATE_DIR")
        pointer = None if not state_dir else Path(state_dir).expanduser() / "current_run_dir"
        if pointer is not None and pointer.is_file():
            try:
                if pointer.read_text(encoding="utf-8").strip() == str(self.run_dir):
                    pointer.unlink()
            except OSError:
                pass

    def _copy_service_logs(self) -> None:
        state_dir = os.environ.get("PVSG_SERVICE_STATE_DIR")
        if not state_dir:
            return
        for name in ("foundation.log", "masa.log"):
            source = Path(state_dir) / name
            if source.is_file():
                shutil.copy2(source, self._logs_dir / name)

    def _write_summary_and_report(self) -> None:
        event_counts: dict[str, int] = {}
        for event in self._events:
            event_type = str(event.get("event_type", "unknown"))
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
        summary = {
            "schema_version": 1,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "event_count": len(self._events),
            "event_counts": event_counts,
            "files": {
                "status": "status.jsonl",
                "events": "events.jsonl",
                "objects": "objects.csv",
                "empirical_ism_shadow": (
                    None if self._empirical_ism_shadow_stream is None
                    else "empirical_ism_shadow.jsonl"
                ),
                "empirical_ism_voxel_audit": "empirical_ism_audit",
                "report": "report.html",
            },
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        rows = []
        for event in self._events:
            artifacts = event.get("artifacts", {})
            preview = event.get("review_rgb_jpeg") or ""
            snapshot = artifacts.get("ply", "") if isinstance(artifacts, dict) else ""
            preview_link = f'<a href="{preview}">RGB</a>' if preview else ""
            snapshot_link = f'<a href="{snapshot}">PLY</a>' if snapshot else ""
            rows.append(
                "<tr>"
                f"<td>{event.get('frame_index', '')}</td>"
                f"<td>{event.get('event_type', '')}</td>"
                f"<td>{event.get('object_id', '')}</td>"
                f"<td>{event.get('label', '')}</td>"
                f"<td>{event.get('reason', '')}</td>"
                f"<td>{preview_link}</td>"
                f"<td>{snapshot_link}</td>"
                "</tr>"
            )
        report = (
            "<!doctype html><meta charset=\"utf-8\"><title>PVSG Debug Report</title>"
            "<style>body{font-family:sans-serif;margin:24px}table{border-collapse:collapse}"
            "th,td{border:1px solid #ccc;padding:6px;text-align:left}</style>"
            "<h1>PVSG object-centric debug report</h1>"
            f"<p>events: {len(self._events)}</p>"
            "<table><thead><tr><th>frame</th><th>event</th><th>object</th>"
            "<th>label</th><th>reason</th><th>RGB</th><th>snapshot</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )
        (self.run_dir / "report.html").write_text(report, encoding="utf-8")
