"""Humble-side client for the resident live foundation-model server."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import socket
import struct
from time import perf_counter
from typing import Any

import numpy as np
from .mask_codec import encode_packed_mask, decode_mask


def _receive_exact(stream: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = stream.recv(size - len(chunks))
        if not part:
            raise ConnectionError("live perception server closed the connection")
        chunks.extend(part)
    return bytes(chunks)


@dataclass(frozen=True)
class LivePerceptionObservation:
    track_id: int
    label: str
    box_xyxy: tuple[float, float, float, float]
    detector_score: float
    tracking_score: float
    mask: np.ndarray
    dino_feature: np.ndarray


@dataclass(frozen=True)
class LivePerceptionResult:
    observations: tuple[LivePerceptionObservation, ...]
    query_features: dict[str, np.ndarray]
    query_support_pixels: dict[str, int]
    person_mask: np.ndarray
    person_mask_status: dict[str, Any]
    round_trip_ms: float
    server_stage_timings_ms: dict[str, float]
    detector_box_threshold: float | None


class LivePerceptionClient:
    """Request one *fresh* RGB inference from the separate CUDA process."""

    def __init__(self, host: str = "127.0.0.1", port: int = 15991, timeout_s: float = 3.0,
                 *, vocabulary: tuple[str, ...] | None = None, session_id: str | None = None,
                 vocabulary_revision: int = 0):
        if port < 1 or port > 65535 or timeout_s <= 0.0:
            raise ValueError("port and timeout_s must be positive")
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.vocabulary = vocabulary
        self.session_id = session_id
        self.vocabulary_revision = int(vocabulary_revision)
        if vocabulary is not None and (not vocabulary or not session_id):
            raise ValueError("dynamic vocabulary requires labels and session_id")
        if self.vocabulary_revision < 0:
            raise ValueError("vocabulary_revision must be non-negative")

    def transition_vocabulary(self, vocabulary: tuple[str, ...]) -> None:
        """Make the one controlled calibration-to-runtime prompt transition."""

        labels = tuple(str(label).strip() for label in vocabulary)
        if not labels or any(not label for label in labels):
            raise ValueError("vocabulary must contain non-empty labels")
        if self.vocabulary is None or self.session_id is None:
            raise RuntimeError("cannot transition an unconfigured perception client")
        if self.vocabulary_revision != 0:
            raise RuntimeError("perception vocabulary may transition only once per mapping session")
        self.vocabulary = labels
        self.vocabulary_revision = 1

    def infer(
        self,
        bgr: np.ndarray,
        *,
        frame_key: str,
        feature_query_masks: dict[str, np.ndarray] | None = None,
        detector_box_threshold: float | None = None,
    ) -> LivePerceptionResult:
        try:
            import cv2
        except ImportError as error:
            raise ImportError("OpenCV is required for online perception IPC") from error
        image = np.asarray(bgr)
        if detector_box_threshold is not None and (
            not np.isfinite(detector_box_threshold) or not 0.0 < detector_box_threshold < 1.0
        ):
            raise ValueError("detector_box_threshold must lie in (0, 1)")
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("live perception input must be uint8 BGR image")
        detail = {}
        stage = perf_counter()
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        detail['ipc_request_jpeg_ms'] = (perf_counter() - stage) * 1000
        stage = perf_counter()
        if not ok:
            raise RuntimeError("failed to JPEG-encode RGB for online perception")
        encoded_queries: dict[str, dict] = {}
        for query_id, query_mask in (feature_query_masks or {}).items():
            mask = np.asarray(query_mask, dtype=np.bool_)
            if mask.shape != image.shape[:2]:
                raise ValueError("feature query mask must match BGR image")
            if not np.any(mask):
                continue
            encoded_queries[str(query_id)] = encode_packed_mask(mask)
        detail['ipc_query_encode_ms'] = (perf_counter() - stage) * 1000
        stage = perf_counter()
        request = json.dumps({
            "frame_key": str(frame_key),
            "rgb_jpeg_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
            "feature_query_masks": encoded_queries,
            "mask_encoding": "packbits-v1",
            **({"detector_box_threshold": float(detector_box_threshold)}
               if detector_box_threshold is not None else {}),
            **({"vocabulary": list(self.vocabulary), "session_id": self.session_id,
                "vocabulary_revision": self.vocabulary_revision}
               if self.vocabulary is not None else {}),
        }, separators=(",", ":")).encode("utf-8")
        started = perf_counter()
        detail['ipc_request_json_ms'] = (started - stage) * 1000
        with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as stream:
            stream.sendall(struct.pack("!I", len(request)) + request)
            length = struct.unpack("!I", _receive_exact(stream, 4))[0]
            payload: dict[str, Any] = json.loads(_receive_exact(stream, length))
        if "error" in payload:
            raise RuntimeError(f"live perception failed: {payload['error']}")
        if detector_box_threshold is not None and payload.get("detector_box_threshold") != float(detector_box_threshold):
            raise RuntimeError("calibration detector threshold not acknowledged; restart foundation server")
        if self.vocabulary is not None and (
            payload.get("applied_vocabulary") != list(self.vocabulary)
            or payload.get("session_id") != self.session_id
            or payload.get("vocabulary_revision") != self.vocabulary_revision
        ):
            raise RuntimeError("perception vocabulary/session not acknowledged; update and restart foundation server once")
        detail['ipc_socket_wait_parse_ms'] = (perf_counter() - started) * 1000
        stage = perf_counter()
        observations = []
        for record in payload.get("instances", ()):
            mask = decode_mask(record.get("mask_packed", record.get("mask_png_b64")), image.shape[:2])
            observations.append(
                LivePerceptionObservation(
                    track_id=int(record["track_id"]),
                    label=str(record["label"]),
                    box_xyxy=tuple(float(value) for value in record["box_xyxy"]),
                    detector_score=float(record["detection_score"]),
                    tracking_score=float(record["tracking_score"]),
                    mask=np.asarray(mask > 0, dtype=np.bool_),
                    dino_feature=np.asarray(record["dino_feature"], dtype=np.float32),
                )
            )
        query_features = {
            str(query_id): np.asarray(feature, dtype=np.float32)
            for query_id, feature in dict(payload.get("query_features", {})).items()
        }
        query_support_pixels = {
            str(query_id): int(value)
            for query_id, value in dict(payload.get("query_support_pixels", {})).items()
        }
        person_mask = np.zeros(image.shape[:2], dtype=np.bool_)
        encoded_person_mask = payload.get("person_mask_packed", payload.get("person_mask_png_b64"))
        if encoded_person_mask is not None:
            person_mask = decode_mask(encoded_person_mask, image.shape[:2])
        detail['ipc_response_restore_ms'] = (perf_counter() - stage) * 1000
        return LivePerceptionResult(
            observations=tuple(observations),
            query_features=query_features,
            query_support_pixels=query_support_pixels,
            person_mask=person_mask,
            person_mask_status={
                str(key): value
                for key, value in dict(payload.get("person_mask_status", {"state": "UNAVAILABLE"})).items()
            },
            round_trip_ms=(perf_counter() - started) * 1e3,
            server_stage_timings_ms={
                **detail,
                **{str(name): float(value)
                   for name, value in dict(payload.get("stage_timings_ms", {})).items()},
            },
            detector_box_threshold=(
                float(payload["detector_box_threshold"])
                if isinstance(payload.get("detector_box_threshold"), (int, float))
                and 0.0 <= float(payload["detector_box_threshold"]) <= 1.0
                else None
            ),
        )
