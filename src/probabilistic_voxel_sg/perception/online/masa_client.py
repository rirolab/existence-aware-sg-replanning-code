"""Small IPC client for the dedicated official-MASA process."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import socket
import struct
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D
from probabilistic_voxel_sg.perception.tracking.contracts import Track2D


def _receive_exact(stream: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = stream.recv(size - len(chunks))
        if not part:
            raise ConnectionError("MASA tracking server closed the connection")
        chunks.extend(part)
    return bytes(chunks)


@dataclass(frozen=True)
class MasaTrackingClient:
    """Send fresh GroundingDINO boxes to the stateful official MASA server."""

    host: str = "127.0.0.1"
    port: int = 15992
    timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535 or self.timeout_s <= 0.0:
            raise ValueError("MASA port and timeout_s must be positive")

    def associate(
        self,
        image_bgr: np.ndarray,
        detections: Sequence[Detection2D],
        *,
        frame_index: int,
    ) -> list[Track2D]:
        try:
            import cv2
        except ImportError as error:
            raise ImportError("OpenCV is required for MASA IPC") from error
        image = np.asarray(image_bgr)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("MASA input must be uint8 BGR image")
        stage = perf_counter()
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("failed to JPEG-encode image for MASA")
        request = {
            "frame_index": int(frame_index),
            "image_jpeg_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
            "detections": [
                {"bbox_xyxy": list(item.bbox_xyxy), "label": item.label, "score": item.score}
                for item in detections
            ],
        }
        encoded_request = json.dumps(request, separators=(",", ":")).encode("utf-8")
        encode_ms = (perf_counter() - stage) * 1000
        stage = perf_counter()
        with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as stream:
            stream.sendall(struct.pack("!I", len(encoded_request)) + encoded_request)
            response_size = struct.unpack("!I", _receive_exact(stream, 4))[0]
            response: dict[str, Any] = json.loads(_receive_exact(stream, response_size))
        if "error" in response:
            raise RuntimeError(f"MASA tracking failed: {response['error']}")
        object.__setattr__(self, 'last_timings_ms', {
            'masa_request_encode_ms': encode_ms,
            'masa_socket_wait_ms': (perf_counter() - stage) * 1000,
            **response.get('timings_ms', {}),
        })
        return [
            Track2D(
                track_id=int(item["track_id"]),
                bbox_xyxy=tuple(float(value) for value in item["bbox_xyxy"]),
                label=str(item["label"]),
                detection_score=float(item["detection_score"]),
                tracking_score=float(item["tracking_score"]),
                source_detection_index=int(item["source_detection_index"]),
            )
            for item in response.get("tracks", ())
        ]
