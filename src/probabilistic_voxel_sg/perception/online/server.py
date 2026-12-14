"""TCP process serving fresh foundation-model evidence to the Humble mapper."""

from __future__ import annotations

import argparse
import base64
import faulthandler
import json
from pathlib import Path
import signal
import socketserver
import struct
import threading
from time import perf_counter

import numpy as np
from .mask_codec import encode_packed_mask, decode_mask

from probabilistic_voxel_sg.perception.detection import (
    default_detection_config_path,
    load_grounding_dino_thresholds,
)
from probabilistic_voxel_sg.perception.features.masked_crop import (
    default_dino_appearance_config_path,
    load_dino_appearance_config,
)

from .runtime import LivePerceptionConfig, LivePerceptionEngine
from .person_mask import load_foreground_occlusion_config


def _receive_exact(stream, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = stream.recv(size - len(chunks))
        if not part:
            raise ConnectionError("perception client closed the connection")
        chunks.extend(part)
    return bytes(chunks)


def _encode_mask(mask: np.ndarray) -> str:
    try:
        import cv2
    except ImportError as error:
        raise ImportError("OpenCV is required for online mask encoding") from error
    ok, encoded = cv2.imencode(".png", np.asarray(mask, dtype=np.uint8) * 255)
    if not ok:
        raise RuntimeError("failed to PNG-encode MobileSAM mask")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _decode_mask(value: object) -> np.ndarray:
    try:
        import cv2
    except ImportError as error:
        raise ImportError("OpenCV is required for online mask decoding") from error
    encoded = base64.b64decode(str(value).encode("ascii"))
    mask = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("feature query mask is unreadable")
    return np.asarray(mask > 0, dtype=np.bool_)


def _response(engine: LivePerceptionEngine, request: dict[str, object]) -> dict[str, object]:
    try:
        import cv2
    except ImportError as error:
        raise ImportError("OpenCV is required for online RGB decoding") from error
    stage = perf_counter()
    payload = base64.b64decode(str(request["rgb_jpeg_b64"]).encode("ascii"))
    bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("request RGB JPEG is unreadable")
    jpeg_ms = (perf_counter() - stage) * 1000
    started = perf_counter()
    raw_queries = request.get("feature_query_masks", {})
    if not isinstance(raw_queries, dict):
        raise ValueError("feature_query_masks must be a mapping")
    query_masks = {
        str(query_id): decode_mask(encoded, bgr.shape[:2])
        for query_id, encoded in raw_queries.items()
    }
    query_ms = (perf_counter() - started) * 1000
    if "vocabulary" in request or "session_id" in request:
        engine.configure_request(
            request.get("vocabulary"), request.get("session_id"),
            request.get("vocabulary_revision", 0),
        )
    elif getattr(engine, "_request_session", None) is not None:
        raise ValueError("legacy request cannot join an active configured mapping session")
    threshold = request.get("detector_box_threshold")
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 < threshold < 1.0:
            raise ValueError("detector_box_threshold must lie in (0, 1)")
    result = engine.infer(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        feature_query_masks=query_masks,
        **({"detector_box_threshold": threshold} if threshold is not None else {}),
    )
    stage = perf_counter()
    packed = request.get("mask_encoding") == "packbits-v1"
    encode = encode_packed_mask if packed else _encode_mask
    response = {
        **({"applied_vocabulary": list(engine._request_vocabulary),
            "session_id": engine._request_session,
            "vocabulary_revision": engine._request_vocabulary_revision}
           if "vocabulary" in request else {}),
        "frame_key": request.get("frame_key"),
        "detector_box_threshold": engine.config.detector_thresholds.box_threshold if threshold is None else threshold,
        "inference_ms": (perf_counter() - started) * 1000.0,
        "stage_timings_ms": result.stage_timings_ms,
        "instances": [
            {
                "track_id": item.track.track_id,
                "label": item.track.label,
                "box_xyxy": list(item.track.bbox_xyxy),
                "detection_score": item.detector_score,
                "tracking_score": item.track.tracking_score,
                ("mask_packed" if packed else "mask_png_b64"): encode(item.mask),
                "dino_feature": item.dino_feature.astype(float).tolist(),
            }
            for item in result.instances
        ],
        "query_features": {
            query_id: feature.astype(float).tolist()
            for query_id, feature in result.query_features.items()
        },
        "query_support_pixels": result.query_support_pixels,
        ("person_mask_packed" if packed else "person_mask_png_b64"): encode(result.person_mask.mask),
        "person_mask_status": {
            "state": result.person_mask.state,
            "person_count": result.person_mask.person_count,
            "inference_ms": result.person_mask.inference_ms,
            "pixels": int(np.count_nonzero(result.person_mask.mask)),
            "error": result.person_mask.error,
        },
    }
    response['stage_timings_ms'].update({
        'ipc_server_jpeg_decode_ms': jpeg_ms,
        'ipc_server_query_decode_ms': query_ms,
        'ipc_server_response_build_ms': (perf_counter() - stage) * 1000,
    })
    return response


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve live GroundingDINO/MobileSAM/DINOv3 evidence")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=15991)
    parser.add_argument("--grounding-dino-repo", type=Path, required=True)
    parser.add_argument("--grounding-dino-config", type=Path, required=True)
    parser.add_argument("--grounding-dino-checkpoint", type=Path, required=True)
    parser.add_argument("--grounding-dino-text-encoder", type=Path, required=True)
    parser.add_argument("--mobile-sam-weights", type=Path, required=True)
    parser.add_argument("--dinov3-checkpoint", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector-config", type=Path, default=default_detection_config_path())
    parser.add_argument("--dino-appearance-config", type=Path, default=default_dino_appearance_config_path())
    parser.add_argument("--box-threshold", type=float, help="temporary override of detector config")
    parser.add_argument("--text-threshold", type=float, help="temporary override of detector config")
    parser.add_argument("--nms-iou", type=float, help="temporary override of detector config")
    parser.add_argument("--masa-host", default="127.0.0.1")
    parser.add_argument("--masa-port", type=int, default=15992)
    parser.add_argument(
        "--foreground-occlusion-config", type=Path,
        default=Path(__file__).resolve().parents[4] / "configs/perception/foreground_occlusion.yaml",
    )
    parser.add_argument("--person-segmentation-weights", type=Path)
    parser.add_argument("--person-segmentation-device", default="0")
    return parser


def limit_cpu_threads() -> None:
    """Cap torch CPU threads (PVSG_SERVER_CPU_THREADS, default 8); OpenCV runs serially.

    The defaults use every core (192 torch / 384 OpenCV threads on the shared
    lab host). MASA then stalled for seconds inside cv2.resize waiting on its
    OpenCV pool, past the 5 s client timeout; an 8-thread OpenCV pool still
    stalled there once (faulthandler dumps, 2026-11-03).
    """
    import os
    import cv2
    import torch

    threads = int(os.environ.get("PVSG_SERVER_CPU_THREADS", "8"))
    torch.set_num_threads(threads)
    cv2.setNumThreads(0)
    print(f"cpu threads: torch={torch.get_num_threads()} opencv={cv2.getNumThreads()}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # `kill -USR1 <pid>` prints every thread's stack to stderr for hang diagnosis.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    limit_cpu_threads()
    thresholds = load_grounding_dino_thresholds(args.detector_config)
    appearance_config = load_dino_appearance_config(args.dino_appearance_config)
    foreground_occlusion = load_foreground_occlusion_config(
        args.foreground_occlusion_config
    )
    if args.box_threshold is not None:
        thresholds = type(thresholds)(args.box_threshold, thresholds.text_threshold, thresholds.nms_iou)
    if args.text_threshold is not None:
        thresholds = type(thresholds)(thresholds.box_threshold, args.text_threshold, thresholds.nms_iou)
    if args.nms_iou is not None:
        thresholds = type(thresholds)(thresholds.box_threshold, thresholds.text_threshold, args.nms_iou)
    engine = LivePerceptionEngine(
        LivePerceptionConfig(
            grounding_dino_repo=args.grounding_dino_repo,
            grounding_dino_config=args.grounding_dino_config,
            grounding_dino_checkpoint=args.grounding_dino_checkpoint,
            grounding_dino_text_encoder=args.grounding_dino_text_encoder,
            mobile_sam_weights=args.mobile_sam_weights,
            dinov3_checkpoint=args.dinov3_checkpoint,
            vocabulary=tuple(args.classes),
            device=args.device,
            detector_thresholds=thresholds,
            appearance_config=appearance_config,
            masa_host=args.masa_host,
            masa_port=args.masa_port,
            foreground_occlusion=foreground_occlusion,
            person_segmentation_weights=args.person_segmentation_weights,
            person_segmentation_device=args.person_segmentation_device,
        )
    )

    inference_lock = threading.Lock()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                length = struct.unpack("!I", _receive_exact(self.request, 4))[0]
                request = json.loads(_receive_exact(self.request, length))
                with inference_lock:
                    payload = _response(engine, request)
            except Exception as error:
                payload = {"error": f"{type(error).__name__}: {error}"}
            encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.request.sendall(struct.pack("!I", len(encoded)) + encoded)

    class ReusableThreadingTCPServer(socketserver.ThreadingTCPServer):
        # A just-stopped live system can leave TCP in TIME_WAIT.  This is one
        # local model service, so immediate restart is safe and intentional.
        allow_reuse_address = True

    with ReusableThreadingTCPServer((args.host, args.port), Handler) as server:
        server.daemon_threads = True
        print(
            f"live foundation-model server ready at {args.host}:{args.port}; "
            f"detector_config={args.detector_config} box={thresholds.box_threshold:.2f} "
            f"text={thresholds.text_threshold:.2f} "
            f"dino_context={appearance_config.context_fraction:.2f}",
            flush=True,
        )
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
