"""Capture synchronized sensor inputs before the latest-frame queue drops them.

No decoding, masks, object IDs, references or normal labels are produced here.
CameraInfo and timestamp-selected TF are snapshots, never latest-pose guesses.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from types import SimpleNamespace
from typing import Any

import numpy as np

from probabilistic_voxel_sg.core import CameraPose, RGBDFrame
from .startup_observation_buffer import StartupBufferConfig


def _stamp_ns(message):
    return int(message.header.stamp.sec)*1_000_000_000 + int(message.header.stamp.nanosec)


def _camera_info_snapshot(info):
    if info is None:
        return None
    return {"width": int(info.width), "height": int(info.height),
            "k": list(info.k), "d": list(info.d), "r": list(info.r), "p": list(info.p),
            "distortion_model": str(info.distortion_model),
            "frame_id": str(info.header.frame_id), "stamp_ns": _stamp_ns(info)}


@dataclass(frozen=True)
class StartupRGBDSample:
    sample_index: int
    rgb_encoded: bytes
    depth_raw: bytes
    metadata_json: str

    @property
    def metadata(self):
        # Return a fresh dictionary; callers cannot mutate retained metadata.
        return json.loads(self.metadata_json)

    @property
    def nbytes(self):
        return len(self.rgb_encoded)+len(self.depth_raw)+len(self.metadata_json.encode())


class StartupRGBDBuffer:
    def __init__(self, config: StartupBufferConfig):
        self.config = config
        self._lock = Lock()
        self._samples = deque()
        self._state = "capturing" if config.enabled else "disabled"
        self._seen = self._captured = self._evicted = self._oversized = 0
        self._memory = 0
        self._with_info = self._with_pose = 0
        self._thread = None
        self._manifest = self._error = None
        self._sealed_at_s = None

    @property
    def capturing(self):
        with self._lock:
            return self._state == "capturing"

    def capture_messages(self, rgb_message: Any, depth_message: Any, *, camera_info: Any,
                         transforms: dict, T_world_camera: np.ndarray | None,
                         fixed_frame: str, camera_frame: str, rgb_geometry: str,
                         received_at_s: float):
        if not self.capturing:
            return False
        if rgb_geometry not in ("raw", "rect") or not math.isfinite(received_at_s):
            raise ValueError("invalid startup RGB geometry or receipt time")
        pose = None if T_world_camera is None else np.asarray(T_world_camera, dtype=float)
        if pose is not None and (pose.shape != (4, 4) or not np.isfinite(pose).all()):
            raise ValueError("startup camera pose must be finite 4x4 or unavailable")
        rgb = bytes(rgb_message.data)
        depth = bytes(depth_message.data)
        width, height, step = int(depth_message.width), int(depth_message.height), int(depth_message.step)
        if not rgb or width <= 0 or height <= 0 or step <= 0 or len(depth) < height*step:
            raise ValueError("invalid startup sensor payload")
        metadata = {
            "rgb_stamp_ns": _stamp_ns(rgb_message), "depth_stamp_ns": _stamp_ns(depth_message),
            "received_at_monotonic_s": received_at_s,
            "rgb_format": str(rgb_message.format), "rgb_frame_id": str(rgb_message.header.frame_id),
            "rgb_geometry": rgb_geometry, "depth_encoding": str(depth_message.encoding),
            "depth_frame_id": str(depth_message.header.frame_id),
            "depth_width": width, "depth_height": height, "depth_step_bytes": step,
            "depth_is_bigendian": bool(depth_message.is_bigendian),
            "camera_info": _camera_info_snapshot(camera_info),
            "fixed_frame": str(fixed_frame), "camera_frame": str(camera_frame),
            "T_world_camera": None if pose is None else pose.tolist(),
            "pose_policy": "available_tf_at_or_before_rgb_stamp",
            "transforms_at_rgb_stamp": [
                {"parent": str(parent), "child": str(child), "matrix": np.asarray(matrix).tolist()}
                for (parent, child), matrix in sorted(transforms.items())
            ],
            "measurement_status": "not_computed", "exclusion_status": "not_applied",
        }
        serialized = json.dumps(metadata, allow_nan=False, separators=(",", ":"))
        with self._lock:
            if self._state != "capturing":
                return False
            index = self._seen
            self._seen += 1
            sample = StartupRGBDSample(index, rgb, depth, serialized)
            if sample.nbytes > self.config.max_memory_mb*1024**2:
                self._oversized += 1
                return False
            self._samples.append(sample)
            self._memory += sample.nbytes
            self._captured += 1
            self._with_info += int(metadata["camera_info"] is not None)
            self._with_pose += int(metadata["T_world_camera"] is not None)
            while len(self._samples) > self.config.max_frames or self._memory > self.config.max_memory_mb*1024**2:
                evicted = self._samples.popleft()
                self._memory -= evicted.nbytes
                evicted_metadata = evicted.metadata
                self._with_info -= int(evicted_metadata["camera_info"] is not None)
                self._with_pose -= int(evicted_metadata["T_world_camera"] is not None)
                self._evicted += 1
        return True

    def records(self):
        with self._lock:
            return tuple(self._samples)

    def status(self):
        with self._lock:
            first = self._samples[0].metadata if self._samples else None
            last = self._samples[-1].metadata if self._samples else None
            return {
                "enabled": self.config.enabled, "state": self._state,
                "max_frames": self.config.max_frames, "max_memory_mb": self.config.max_memory_mb,
                "frames_seen": self._seen, "frames_captured": self._captured,
                "frames_retained": len(self._samples), "frames_evicted": self._evicted,
                "frames_rejected_oversize": self._oversized, "memory_bytes": self._memory,
                "frames_with_camera_info": self._with_info,
                "frames_with_camera_pose": self._with_pose,
                "first_rgb_stamp_ns": first["rgb_stamp_ns"] if first else None,
                "last_rgb_stamp_ns": last["rgb_stamp_ns"] if last else None,
                "sealed_at_monotonic_s": self._sealed_at_s,
                "export_manifest": self._manifest, "export_error": self._error,
                "measurement_status": "not_computed", "ground_truth": "unverified",
                "fit_status": "not_fitted",
            }

    def finish(self, directory: str | Path, *, metadata: dict | None = None):
        with self._lock:
            if self._state != "capturing":
                return
            self._state = "exporting"
            self._sealed_at_s = monotonic()
            samples = tuple(self._samples)
            self._thread = Thread(target=self._export, args=(Path(directory), samples, dict(metadata or {})),
                                  name="pvsg-startup-rgbd-export", daemon=True)
            self._thread.start()

    def wait(self, timeout=None):
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def _export(self, directory, samples, metadata):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            entries = []
            for sample in samples:
                path = directory/f"sample_{sample.sample_index:06d}.npz"
                temporary = path.with_name("."+path.name+".tmp")
                with temporary.open("wb") as stream:
                    # JPEG is already compressed. Avoid recompressing native depth
                    # and competing with mapping CPU work during startup.
                    np.savez(stream, schema_version=np.int64(1), kind="startup_rgbd_unprocessed_v1",
                             sample_index=sample.sample_index,
                             rgb_encoded=np.frombuffer(sample.rgb_encoded, dtype=np.uint8),
                             depth_raw=np.frombuffer(sample.depth_raw, dtype=np.uint8),
                             metadata_json=sample.metadata_json)
                temporary.replace(path)
                m = sample.metadata
                entries.append({"path": path.name, "sample_index": sample.sample_index,
                                "rgb_stamp_ns": m["rgb_stamp_ns"], "depth_stamp_ns": m["depth_stamp_ns"],
                                "camera_info_available": m["camera_info"] is not None,
                                "camera_pose_available": m["T_world_camera"] is not None})
            path = directory/"manifest.json"
            manifest = {"schema_version": 1, "purpose": "startup_rgbd_unprocessed_diagnostics",
                        "change_free": False, "ground_truth": "unverified", "fit_status": "not_fitted",
                        "measurement_status": "not_computed", "frames": entries, "metadata": metadata,
                        "buffer_summary": {**self.status(), "state": "exported", "export_manifest": str(path)}}
            temporary = directory/".manifest.json.tmp"
            temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
            temporary.replace(path)
            with self._lock:
                self._manifest, self._state = str(path), "exported"
        except Exception as error:
            with self._lock:
                self._error = f"{type(error).__name__}: {error}"
                self._state = "export_failed"


def load_startup_rgbd_sample(path: str | Path) -> StartupRGBDSample:
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema_version"]) != 1 or str(data["kind"].item()) != "startup_rgbd_unprocessed_v1":
            raise ValueError("unsupported startup RGB-D sample schema")
        return StartupRGBDSample(int(data["sample_index"]), data["rgb_encoded"].tobytes(),
                                 data["depth_raw"].tobytes(), str(data["metadata_json"].item()))


def decode_startup_rgbd_sample(sample: StartupRGBDSample) -> RGBDFrame:
    """Offline RGB rectification and depth decoding, without masks or inference.

    Missing CameraInfo/pose is explicit invalid input; no identity pose fallback.
    Robot/person/workspace exclusions still need applying before calibration.
    """
    import cv2
    from probabilistic_voxel_sg.geometry.input.rgb_rectification import RGBRectifier
    from probabilistic_voxel_sg.geometry.input import decode_oak_depth_16uc1
    m = sample.metadata
    if m["camera_info"] is None or m["T_world_camera"] is None:
        raise ValueError("startup RGB-D CameraInfo or timestamp-selected pose unavailable")
    if m["depth_encoding"].upper() != "16UC1":
        raise ValueError("unsupported startup depth encoding")
    bgr = cv2.imdecode(np.frombuffer(sample.rgb_encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("unreadable startup compressed RGB")
    bgr, intrinsics = RGBRectifier(m["rgb_geometry"]).prepare(bgr, SimpleNamespace(**m["camera_info"]))
    depth = decode_oak_depth_16uc1(sample.depth_raw, width=m["depth_width"], height=m["depth_height"],
                                  step_bytes=m["depth_step_bytes"], is_bigendian=m["depth_is_bigendian"])
    return RGBDFrame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth, intrinsics, CameraPose(m["T_world_camera"]),
                     m["rgb_stamp_ns"]/1e9, m["camera_frame"])
