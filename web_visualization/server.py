"""Read-only browser view of the live scene graph.

Subscribes to the topics published by the scene-graph runtime
(synchronized RGB, voxel clouds, object belief status) and serves one page
with the RGB image, optional voxel/2D/3D box overlays and the scene graph.
Nothing here writes back to the runtime: the page only displays state.
"""

from __future__ import annotations

import argparse
import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from probabilistic_voxel_sg.scene_graph.lifecycle import scene_graph_active
from web_visualization.bbox_projection import project_aabb


WEB_ROOT = Path(__file__).resolve().parent / "web"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8091
DEFAULT_MAX_POINTS = 6000
FRAME_HISTORY = 24


def _message_stamp_ns(message) -> int | None:
    """Return a ROS header timestamp as an exact integer nanosecond key."""

    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    seconds = getattr(stamp, "sec", None)
    nanoseconds = getattr(stamp, "nanosec", None)
    if seconds is None or nanoseconds is None:
        return None
    return int(seconds) * 1_000_000_000 + int(nanoseconds)


def _trim_history(history: dict[int, object]) -> None:
    """Bound per-topic frame history while keeping recent ROS samples."""

    while len(history) > FRAME_HISTORY:
        del history[min(history)]


def _decode_rgb_image(message) -> np.ndarray:
    """Decode the rgb8/bgr8 image published by the PVSG replay node."""

    height = int(message.height)
    width = int(message.width)
    step = int(message.step)
    encoding = str(message.encoding).lower()
    channels = 1 if encoding in {"mono8", "8uc1"} else 4 if "rgba" in encoding or "bgra" in encoding else 3
    raw = np.frombuffer(bytes(message.data), dtype=np.uint8)
    required = height * step
    if height <= 0 or width <= 0 or step < width * channels or raw.size < required:
        raise ValueError("invalid ROS image dimensions or buffer")
    image = raw[:required].reshape(height, step)[:, : width * channels]
    image = image.reshape(height, width, channels)
    if channels == 1:
        return np.repeat(image, 3, axis=2)
    if encoding in {"bgr8", "bgra8"}:
        return np.ascontiguousarray(image[:, :, :3][:, :, ::-1])
    return np.ascontiguousarray(image[:, :, :3])


def _decode_xyzrgb_cloud(message, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode the fixed XYZRGB PointCloud2 layout used by PVSG."""

    width = int(message.width)
    height = int(message.height)
    point_step = int(message.point_step)
    row_step = int(message.row_step)
    if width <= 0 or height <= 0 or point_step < 16:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    raw = np.frombuffer(bytes(message.data), dtype=np.uint8)
    if raw.size < row_step * height:
        raise ValueError("invalid ROS point cloud buffer")
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")],
        align=False,
    )
    values = np.ndarray(
        (height, width),
        dtype=dtype,
        buffer=raw,
        strides=(row_step, point_step),
    ).reshape(-1)
    points = np.column_stack((values["x"], values["y"], values["z"])).astype(
        np.float32, copy=False
    )
    packed = np.asarray(values["rgb"], dtype="<f4").copy().view("<u4")
    colors = np.column_stack(
        ((packed >> 16) & 255, (packed >> 8) & 255, packed & 255)
    ).astype(np.uint8, copy=False)
    valid = np.isfinite(points).all(axis=1)
    points, colors = points[valid], colors[valid]
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points, colors = points[indices], colors[indices]
    return points, colors


def _jpeg_from_rgb(rgb: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )
    if not ok:
        raise ValueError("could not encode RGB image")
    return encoded.tobytes()


def _parse_json_message(message) -> dict:
    payload = json.loads(str(message.data))
    return payload if isinstance(payload, dict) else {}


def _transform_components_to_matrix(translation, quaternion) -> np.ndarray:
    """Convert one ROS parent->child transform to a homogeneous matrix."""

    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm([x, y, z, w]))
    if norm <= 1e-12:
        raise ValueError("ROS transform quaternion must be non-zero")
    x, y, z, w = np.asarray([x, y, z, w]) / norm
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


def _resolve_transform_chain(
    transforms: dict[tuple[str, str], np.ndarray], target: str, source: str
):
    """Return target_T_source from parent_T_child transforms."""

    target, source = str(target).lstrip("/"), str(source).lstrip("/")
    if target == source:
        return np.eye(4, dtype=np.float64)
    adjacency: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (parent, child), matrix in transforms.items():
        adjacency.setdefault(parent, []).append((child, matrix))
        adjacency.setdefault(child, []).append((parent, np.linalg.inv(matrix)))
    queue = [(target, np.eye(4, dtype=np.float64))]
    visited = {target}
    while queue:
        frame, target_from_frame = queue.pop(0)
        for neighbour, frame_from_neighbour in adjacency.get(frame, []):
            if neighbour in visited:
                continue
            target_from_neighbour = target_from_frame @ frame_from_neighbour
            if neighbour == source:
                return target_from_neighbour
            visited.add(neighbour)
            queue.append((neighbour, target_from_neighbour))
    return None


def _normalise_status(payload: dict) -> dict:
    """Give the browser one stable object/edge schema."""

    payload = copy.deepcopy(payload)
    objects = []
    for raw in (*payload.get("structures", ()), *payload.get("objects", ())):
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        item["scene_graph_active"] = scene_graph_active(item)
        raw["scene_graph_active"] = item["scene_graph_active"]
        item["id"] = str(item.get("object_id", item.get("id", "")))
        item["category"] = str(item.get("label", item.get("category", item["id"])))
        item.pop("object_id", None)
        objects.append(item)
    edges = payload.get("scene_graph", payload.get("edges", ()))
    edges = [dict(edge) for edge in edges if isinstance(edge, dict)]
    inactive_ids = {item["id"] for item in objects if not item["scene_graph_active"]}
    edges = [edge for edge in edges
             if edge.get("child") not in inactive_ids and edge.get("parent") not in inactive_ids]
    known_ids = {item["id"] for item in objects}
    for edge in edges:
        if edge.get("relation") == "held_by" and edge.get("parent") not in known_ids:
            gripper = str(edge["parent"])
            objects.append({"id": gripper, "category": "right gripper", "label": "right gripper",
                            "existence_probability": 1.0, "virtual": True})
            known_ids.add(gripper)
    return {
        "frame_index": payload.get("frame_index"),
        "objects": objects,
        "edges": edges,
        "online_structures": payload.get("online_structures", []),
        "stateful_structures": payload.get("stateful_structures", []),
        "raw": payload,
    }


def _observation_boxes_2d(raw: dict) -> list[dict]:
    """Return valid current-frame perception boxes, without inferring graph identity."""

    boxes = []
    # Empty current detections must not fall back to stale/registered boxes.
    observations = raw.get("detection_observations", raw.get("observations"))
    for observation in observations or ():
        if not isinstance(observation, dict):
            continue
        coords = observation.get("bbox_xyxy")
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in coords)
            score = float(observation["detector_score"])
        except (KeyError, TypeError, ValueError):
            continue
        if (not np.isfinite((x1, y1, x2, y2, score)).all()
                or x2 <= x1 or y2 <= y1 or not 0.0 <= score <= 1.0):
            continue
        boxes.append({
            "bbox_xyxy": [x1, y1, x2, y2],
            "label": str(observation.get("label", "object")),
            "detector_score": score,
        })
    return boxes



class VisualizationState:
    """Thread-safe latest-value state shared by ROS callbacks and HTTP clients."""

    def __init__(
        self,
        max_points: int = DEFAULT_MAX_POINTS,
        *,
        fixed_frame: str = "base_link",
        camera_frame: str = "oak_rgb_camera_optical_frame",
    ):
        self.max_points = max(1, int(max_points))
        self.condition = threading.Condition()
        # Camera JPEGs go straight to the browser; mapper-synchronous RGB is
        # kept separately so overlays never drift from their image.
        self.live_rgb_jpg: bytes | None = None
        self.live_rgb_revision = 0
        self.rgb_jpg: bytes | None = None
        self.rgb_revision = 0
        self._rgb_by_stamp: dict[int, bytes] = {}
        self.status = _normalise_status({})
        self._status_by_stamp: dict[int, dict] = {}
        self.metrics: dict = {}
        self.clouds: dict[str, dict] = {}
        self._clouds_by_stamp: dict[str, dict[int, dict]] = {}
        self.fixed_frame = str(fixed_frame)
        self.camera_frame = str(camera_frame)
        self.camera: dict | None = None
        self.transforms: dict[tuple[str, str], np.ndarray] = {}
        self._source_key = None
        self._source_changed_at = None
        self.updated_at = time.time()

    def update_rgb(self, message) -> None:
        jpg = _jpeg_from_rgb(_decode_rgb_image(message))
        stamp_ns = _message_stamp_ns(message)
        with self.condition:
            self.rgb_jpg = jpg
            self.rgb_revision += 1
            if stamp_ns is not None:
                self._rgb_by_stamp[stamp_ns] = jpg
                _trim_history(self._rgb_by_stamp)
            self.updated_at = time.time()
            self.condition.notify_all()

    def update_live_rgb(self, message) -> None:
        """Store camera JPEG bytes without decoding/re-encoding."""

        jpg = bytes(message.data)
        if not jpg:
            return
        with self.condition:
            self.live_rgb_jpg = jpg
            self.live_rgb_revision += 1
            self.updated_at = time.time()
            self.condition.notify_all()

    def update_status(self, payload: dict) -> None:
        stamp_ns = payload.get("frame_stamp_ns")
        with self.condition:
            source = payload.get("frame_stamp_ns", payload.get("frame_index"))
            key = (payload.get("mapping_session_id"), source)
            if source is not None and key != self._source_key:
                self._source_key = key
                self._source_changed_at = time.monotonic()
            status = _normalise_status(payload)
            self.status = status
            if isinstance(stamp_ns, int):
                self._status_by_stamp[stamp_ns] = status
                _trim_history(self._status_by_stamp)
            self.updated_at = time.time()
            self.condition.notify_all()

    def update_metrics(self, payload: dict) -> None:
        with self.condition:
            self.metrics = dict(payload)
            self.updated_at = time.time()
            self.condition.notify_all()

    def update_cloud(self, name: str, message) -> None:
        points, colors = _decode_xyzrgb_cloud(message, self.max_points)
        stamp_ns = _message_stamp_ns(message)
        with self.condition:
            cloud = {
                "points": points,
                "colors": colors,
                "frame_id": str(getattr(getattr(message, "header", None), "frame_id", "") or self.fixed_frame),
            }
            key = str(name)
            self.clouds[key] = cloud
            if stamp_ns is not None:
                history = self._clouds_by_stamp.setdefault(key, {})
                history[stamp_ns] = cloud
                _trim_history(history)
            self.updated_at = time.time()
            self.condition.notify_all()

    def update_camera_info(self, message) -> None:
        matrix = np.asarray(message.k, dtype=np.float64).reshape(3, 3)
        camera = {
            "width": int(message.width),
            "height": int(message.height),
            "fx": float(matrix[0, 0]),
            "fy": float(matrix[1, 1]),
            "cx": float(matrix[0, 2]),
            "cy": float(matrix[1, 2]),
        }
        if camera["width"] <= 0 or camera["height"] <= 0 or min(camera["fx"], camera["fy"]) <= 0:
            raise ValueError("invalid camera intrinsics")
        with self.condition:
            self.camera = camera
            self.updated_at = time.time()
            self.condition.notify_all()

    def update_transforms(self, message) -> None:
        with self.condition:
            for transform in message.transforms:
                parent = str(transform.header.frame_id).lstrip("/")
                child = str(transform.child_frame_id).lstrip("/")
                self.transforms[(parent, child)] = _transform_components_to_matrix(
                    (
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                    ),
                    (
                        transform.transform.rotation.x,
                        transform.transform.rotation.y,
                        transform.transform.rotation.z,
                        transform.transform.rotation.w,
                    ),
                )
            self.updated_at = time.time()
            self.condition.notify_all()

    def _project_cloud_locked(self, cloud: dict):
        if self.camera is None:
            return None
        frame_id = str(cloud.get("frame_id") or self.fixed_frame)
        transform = _resolve_transform_chain(self.transforms, self.camera_frame, frame_id)
        if transform is None:
            return None
        points = np.asarray(cloud["points"], dtype=np.float32).reshape(-1, 3)
        if not len(points):
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int64)
        camera_points = (transform[:3, :3] @ points.T).T + transform[:3, 3]
        depth = camera_points[:, 2]
        valid = np.isfinite(camera_points).all(axis=1) & (depth > 1e-5)
        camera_points, depth = camera_points[valid], depth[valid]
        if not len(camera_points):
            return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int64)
        u = self.camera["fx"] * camera_points[:, 0] / depth + self.camera["cx"]
        v = self.camera["fy"] * camera_points[:, 1] / depth + self.camera["cy"]
        visible = (
            (u >= 0.0) & (u < self.camera["width"])
            & (v >= 0.0) & (v < self.camera["height"])
        )
        source_indices = np.flatnonzero(valid)[visible]
        return (
            np.column_stack((u[visible], v[visible], depth[visible])).astype(np.float32),
            source_indices.astype(np.int64, copy=False),
        )

    def image(self, name: str, stamp_ns: int | None = None) -> tuple[bytes | None, int]:
        with self.condition:
            if name == "live_rgb":
                return self.live_rgb_jpg, self.live_rgb_revision
            if name == "rgb":
                image = self.rgb_jpg if stamp_ns is None else self._rgb_by_stamp.get(stamp_ns)
                return image, self.rgb_revision
            raise ValueError(f"unknown image stream: {name}")

    def _coherent_frame_locked(self) -> tuple[int | None, dict]:
        """Select the newest status/RGB/movable-cloud sample with one stamp."""

        movable = self._clouds_by_stamp.get("movable", {})
        stamps = set(self._status_by_stamp) & set(self._rgb_by_stamp) & set(movable)
        if not stamps:
            return None, self.status
        stamp_ns = max(stamps)
        return stamp_ns, self._status_by_stamp[stamp_ns]

    def json_payload(self) -> bytes:
        with self.condition:
            frame_stamp_ns, status = self._coherent_frame_locked()
            raw = status.get("raw", {})
            bbox_transform = _resolve_transform_chain(self.transforms, self.camera_frame, self.fixed_frame)
            bbox_ready = frame_stamp_ns is not None and self.camera is not None and bbox_transform is not None
            boxes = []
            if bbox_ready:
                for obj in status.get("objects", []):
                    if not obj.get("scene_graph_active", True):
                        continue
                    segments = project_aabb(obj.get("world_obb") or obj.get("world_aabb"), bbox_transform, self.camera)
                    if segments:
                        boxes.append({"id": str(obj["id"]), "segments": segments,
                                      "color": obj.get("visual_color_rgb", [0, 210, 190])})
            clouds = {}
            for name, cloud in self.clouds.items():
                if frame_stamp_ns is not None:
                    cloud = self._clouds_by_stamp.get(name, {}).get(frame_stamp_ns, cloud)
                points = np.asarray(cloud["points"], dtype=np.float32).reshape(-1, 3)
                colors = np.asarray(cloud["colors"], dtype=np.uint8).reshape(-1, 3)
                item = {"colors": colors.tolist(), "point_count": int(len(points))}
                projected = self._project_cloud_locked({**cloud, "points": points})
                if projected is not None:
                    projection, source_indices = projected
                    item["colors"] = colors[source_indices].tolist()
                    item["projection"] = projection.tolist()
                    item["projection_count"] = int(len(projection))
                else:
                    item["points"] = points.tolist()
                clouds[name] = item
            latest_raw = self.status.get("raw", {})
            payload = {
                "mapping_session_id": raw.get("mapping_session_id"),
                "source_frame_stamp_ns": raw.get("frame_stamp_ns"),
                "observation_age_s": (None if self._source_changed_at is None
                                      else max(0, time.monotonic() - self._source_changed_at)),
                "perception_vocabulary": raw.get("perception_vocabulary", []),
                "perception_phase": raw.get("perception_phase"),
                "perception_config_verified": raw.get("perception_config_verified", False),
                "detection_thresholds": raw.get("detection_thresholds", {}),
                "object_absence_policy": raw.get("object_absence_policy", {}),
                "reactivated_object_ids": raw.get("reactivated_object_ids", []),
                "frame_index": status.get("frame_index"),
                "frame_stamp_ns": frame_stamp_ns,
                "frame_coherent": frame_stamp_ns is not None,
                "detections_2d_ready": frame_stamp_ns is not None,
                "detections_2d": _observation_boxes_2d(raw) if frame_stamp_ns is not None else [],
                "bbox_projection_ready": bbox_ready,
                "bbox_projection": boxes,
                "rgb_url": (f"/image/rgb.jpg?stamp_ns={frame_stamp_ns}"
                            if frame_stamp_ns is not None else None),
                "live_rgb_revision": self.live_rgb_revision,
                "foreground": raw.get("foreground_occlusion", {}),
                "holding_gate": raw.get("holding_gate", {}),
                "objects": status.get("objects", []),
                "edges": status.get("edges", []),
                "online_structures": status.get("online_structures", []),
                "stateful_structures": status.get("stateful_structures", []),
                # Calibration progress can advance without a new RGB frame.
                "workspace_calibration": latest_raw.get("workspace_calibration"),
                "object_calibration": latest_raw.get("object_calibration"),
                "task_readiness": latest_raw.get("task_readiness"),
                "clouds": clouds,
                "camera": {**(self.camera or {}), "aligned": self.camera is not None and bool(self.transforms)},
                "metrics": self.metrics,
                "rgb_revision": self.rgb_revision,
                "updated_at": self.updated_at,
            }
        return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/scene_graph.css": ("scene_graph.css", "text/css; charset=utf-8"),
    "/scene_graph.js": ("scene_graph.js", "text/javascript; charset=utf-8"),
    "/scene_graph_model.mjs": ("scene_graph_model.mjs", "text/javascript; charset=utf-8"),
    "/object_state.mjs": ("object_state.mjs", "text/javascript; charset=utf-8"),
}
IMAGE_PATHS = {"/image/rgb.jpg": "rgb", "/image/live-rgb.jpg": "live_rgb"}
STREAM_PATHS = {"/stream/rgb.mjpg": "rgb", "/stream/live-rgb.mjpg": "live_rgb"}


def make_handler(state: VisualizationState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _send(self, content_type: str, body: bytes, status: int = 200):
            # A browser reload between snapshot and send is a normal disconnect.
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            request = urlparse(self.path)
            path = request.path
            if path == "/api/state":
                self._send("application/json; charset=utf-8", state.json_payload())
                return
            if path in STREAM_PATHS:
                self._stream(STREAM_PATHS[path])
                return
            if path in IMAGE_PATHS:
                values = parse_qs(request.query).get("stamp_ns", [])
                try:
                    stamp_ns = int(values[0]) if values else None
                except ValueError:
                    self.send_error(400, "invalid stamp_ns")
                    return
                jpg, _ = state.image(IMAGE_PATHS[path], stamp_ns)
                if jpg is None:
                    self.send_error(404, "RGB image not available yet")
                else:
                    self._send("image/jpeg", jpg)
                return
            asset = ASSETS.get(path)
            if asset is None:
                self.send_error(404)
                return
            self._send(asset[1], (WEB_ROOT / asset[0]).read_bytes())

        def _stream(self, name: str):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_revision = -1
            try:
                while True:
                    with state.condition:
                        state.condition.wait(timeout=1.0)
                        jpg, revision = state.image(name)
                    if jpg is None or revision == last_revision:
                        continue
                    last_revision = revision
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode("ascii") + b"\r\n\r\n" + jpg + b"\r\n"
                    )
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--use-sim-time", action="store_true", help="use the bag /clock")
    parser.add_argument("--max-points", type=int, default=DEFAULT_MAX_POINTS)
    parser.add_argument("--rgb-topic", default="/pvsg/synchronized_rgb")
    parser.add_argument("--live-rgb-topic", default="/oak/rgb/image_rect/compressed",
                        help="CompressedImage topic for the overlay-free live view")
    parser.add_argument("--structure-topic", default="/pvsg/structure_voxels")
    parser.add_argument("--movable-topic", default="/pvsg/movable_object_voxels")
    parser.add_argument("--stateful-topic", default="/pvsg/stateful_structure_voxels")
    parser.add_argument("--status-topic", default="/pvsg/object_belief_status")
    parser.add_argument("--metrics-topic", default="/pvsg/processing_metrics")
    parser.add_argument("--camera-info-topic", default="/oak/rgb/camera_info_rect")
    parser.add_argument("--tf-static-topic", default="/tf_static")
    parser.add_argument("--fixed-frame", default="base_link")
    parser.add_argument("--camera-frame", default="oak_rgb_camera_optical_frame")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 1 <= args.port <= 65535 or args.max_points < 1:
        raise ValueError("port or max-points is outside the valid range")
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage
    except ImportError as error:
        raise ImportError("ROS 2 Humble Python packages are required") from error

    state = VisualizationState(
        max_points=args.max_points, fixed_frame=args.fixed_frame, camera_frame=args.camera_frame,
    )

    class SceneGraphWebNode(Node):
        def __init__(self):
            super().__init__("pvsg_web_visualization", parameter_overrides=[
                Parameter("use_sim_time", value=args.use_sim_time),
            ])
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            tf_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(Image, args.rgb_topic, state.update_rgb, qos)
            self.create_subscription(CompressedImage, args.live_rgb_topic, state.update_live_rgb,
                                     qos_profile_sensor_data)
            self.create_subscription(CameraInfo, args.camera_info_topic, state.update_camera_info,
                                     qos_profile_sensor_data)
            self.create_subscription(TFMessage, args.tf_static_topic, state.update_transforms, tf_qos)
            for name, topic in (("structure", args.structure_topic), ("movable", args.movable_topic),
                                ("stateful", args.stateful_topic)):
                self.create_subscription(PointCloud2, topic,
                                         lambda message, name=name: state.update_cloud(name, message), qos)
            self.create_subscription(String, args.status_topic,
                                     lambda message: state.update_status(_parse_json_message(message)), qos)
            self.create_subscription(String, args.metrics_topic,
                                     lambda message: state.update_metrics(_parse_json_message(message)), qos)

    rclpy.init(args=None)
    node = SceneGraphWebNode()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    node.get_logger().info(
        f"scene graph web view: http://127.0.0.1:{args.port} "
        f"rgb={args.rgb_topic} status={args.status_topic} use_sim_time={args.use_sim_time}"
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
