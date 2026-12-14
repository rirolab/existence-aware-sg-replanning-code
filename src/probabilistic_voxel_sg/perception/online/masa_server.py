"""Serve the official stateful MASA ``given_dets`` tracker over local TCP."""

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

from probabilistic_voxel_sg.core import Detection2D
from probabilistic_voxel_sg.perception.tracking.masa_backend import MasaAssociator, MasaRuntimeConfig, OfficialMasaRuntime


def _receive_exact(stream, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = stream.recv(size - len(chunks))
        if not part:
            raise ConnectionError("MASA client closed the connection")
        chunks.extend(part)
    return bytes(chunks)


def _decode_request(request: dict[str, object]) -> tuple[np.ndarray, list[Detection2D]]:
    try:
        import cv2
    except ImportError as error:
        raise ImportError("OpenCV is required for MASA server") from error
    encoded = base64.b64decode(str(request["image_jpeg_b64"]).encode("ascii"))
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("MASA request image is unreadable")
    detections = [
        Detection2D(tuple(float(value) for value in item["bbox_xyxy"]), str(item["label"]), float(item["score"]))
        for item in request.get("detections", ())
    ]
    return image, detections


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve official MASA tracking for live detections")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=15992)
    parser.add_argument("--masa-repo", type=Path, required=True)
    parser.add_argument("--masa-config", type=Path, required=True)
    parser.add_argument("--masa-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--memo-tracklet-frames", type=int, default=90)
    parser.add_argument("--tracker-fps", type=float, default=5.0)
    parser.add_argument("--source-iou-threshold", type=float, default=0.5)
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
    runtime = OfficialMasaRuntime(MasaRuntimeConfig(
        repository=args.masa_repo, config=args.masa_config, checkpoint=args.masa_checkpoint,
        device=args.device, fp16=args.fp16, memo_tracklet_frames=args.memo_tracklet_frames,
        fps=args.tracker_fps,
    ))
    associator = MasaAssociator(runtime, source_iou_threshold=args.source_iou_threshold)
    association_lock = threading.Lock()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                size = struct.unpack("!I", _receive_exact(self.request, 4))[0]
                request = json.loads(_receive_exact(self.request, size))
                stage = perf_counter()
                image, detections = _decode_request(request)
                decode_ms = (perf_counter() - stage) * 1000
                stage = perf_counter()
                # MASA stores past embeddings and tracklets internally; two frames
                # must never mutate that state at the same time.
                with association_lock:
                    tracks = associator.associate(
                        image,
                        detections,
                        frame_index=int(request["frame_index"]),
                        video_length=1_000_000_000,
                    )
                association_ms = (perf_counter() - stage) * 1000
                payload = {'timings_ms': {
                    'masa_server_decode_ms': decode_ms,
                    'masa_server_associate_ms': association_ms,
                    **getattr(runtime, 'last_timings_ms', {}),
                }, "tracks": [
                    {"track_id": track.track_id, "bbox_xyxy": list(track.bbox_xyxy), "label": track.label,
                     "detection_score": track.detection_score, "tracking_score": track.tracking_score,
                     "source_detection_index": track.source_detection_index}
                    for track in tracks
                ]}
            except Exception as error:
                payload = {"error": f"{type(error).__name__}: {error}"}
            encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.request.sendall(struct.pack("!I", len(encoded)) + encoded)

    class ReusableThreadingTCPServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    with ReusableThreadingTCPServer((args.host, args.port), Handler) as server:
        server.daemon_threads = True
        print(f"live MASA tracking server ready at {args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
