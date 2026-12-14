"""Adapter around the official MASA plug-and-play ``given_dets`` API."""

from __future__ import annotations
from time import perf_counter

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Protocol, Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D

from .contracts import Track2D


@dataclass(frozen=True)
class MasaRuntimeConfig:
    repository: Path
    config: Path
    checkpoint: Path
    device: str = "cuda:0"
    fp16: bool = False
    memo_tracklet_frames: int | None = None
    match_score_threshold: float | None = None
    with_categories: bool | None = None
    fps: float | None = None

    def validate(self) -> None:
        for label, path in (
            ("repository", self.repository),
            ("config", self.config),
            ("checkpoint", self.checkpoint),
        ):
            if not Path(path).expanduser().exists():
                raise FileNotFoundError(f"MASA {label} not found: {path}")
        if self.memo_tracklet_frames is not None and self.memo_tracklet_frames < 1:
            raise ValueError("memo_tracklet_frames must be positive")
        if self.match_score_threshold is not None and not (
            0.0 <= self.match_score_threshold <= 1.0
        ):
            raise ValueError("match_score_threshold must be in [0, 1]")
        if self.fps is not None and self.fps <= 0.0:
            raise ValueError("fps must be positive")


@dataclass(frozen=True)
class MasaRawTracks:
    bboxes_xyxy: np.ndarray
    scores: np.ndarray
    track_ids: np.ndarray
    label_ids: np.ndarray

    def __post_init__(self) -> None:
        boxes = np.asarray(self.bboxes_xyxy, dtype=np.float32)
        scores = np.asarray(self.scores, dtype=np.float32)
        track_ids = np.asarray(self.track_ids, dtype=np.int64)
        label_ids = np.asarray(self.label_ids, dtype=np.int64)
        count = boxes.shape[0]
        if boxes.shape != (count, 4):
            raise ValueError("MASA bboxes must have shape (N, 4)")
        if scores.shape != (count,) or track_ids.shape != (count,) or label_ids.shape != (count,):
            raise ValueError("MASA raw track arrays must be index-aligned")
        object.__setattr__(self, "bboxes_xyxy", boxes)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "track_ids", track_ids)
        object.__setattr__(self, "label_ids", label_ids)


class MasaRuntime(Protocol):
    def infer(
        self,
        image_bgr: np.ndarray,
        detections: Sequence[Detection2D],
        label_ids: np.ndarray,
        *,
        frame_index: int,
        video_length: int,
    ) -> MasaRawTracks:
        """Run one ordered frame through a stateful MASA tracker."""


class OfficialMasaRuntime:
    """Lazy official MASA runtime kept out of the package's core environment."""

    def __init__(self, config: MasaRuntimeConfig):
        config.validate()
        self.config = config
        repository = str(Path(config.repository).expanduser().resolve())
        if repository not in sys.path:
            sys.path.insert(0, repository)
        try:
            import torch
            from masa.apis import build_test_pipeline, inference_masa, init_masa
        except ImportError as exc:
            raise ImportError(
                "Official MASA dependencies are unavailable. Run this backend in "
                "the dedicated Python 3.11 MASA environment."
            ) from exc
        cfg_options = {}
        optional_overrides = {
            "model.tracker.memo_tracklet_frames": config.memo_tracklet_frames,
            "model.tracker.match_score_thr": config.match_score_threshold,
            "model.tracker.with_cats": config.with_categories,
            "model.tracker.fps": config.fps,
        }
        cfg_options.update(
            {key: value for key, value in optional_overrides.items() if value is not None}
        )
        self._torch = torch
        self._inference_masa = inference_masa
        self.model = init_masa(
            Path(config.config).expanduser(),
            str(Path(config.checkpoint).expanduser()),
            device=config.device,
            cfg_options=cfg_options or None,
        )
        self.pipeline = build_test_pipeline(self.model.cfg)

    def infer(
        self,
        image_bgr: np.ndarray,
        detections: Sequence[Detection2D],
        label_ids: np.ndarray,
        *,
        frame_index: int,
        video_length: int,
    ) -> MasaRawTracks:
        image = np.asarray(image_bgr)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("MASA input must be a uint8 BGR image")
        items = list(detections)
        labels = np.asarray(label_ids, dtype=np.int64)
        if labels.shape != (len(items),):
            raise ValueError("label_ids must align with detections")
        if items:
            boxes = np.asarray(
                [list(item.bbox_xyxy) + [item.score] for item in items],
                dtype=np.float32,
            )
        else:
            boxes = np.empty((0, 5), dtype=np.float32)
        det_bboxes = self._torch.as_tensor(boxes, device=self.config.device)
        det_labels = self._torch.as_tensor(labels, device=self.config.device)
        pipeline_ms = 0.0
        def measured_pipeline(data):
            nonlocal pipeline_ms
            started = perf_counter()
            output = self.pipeline(data)
            pipeline_ms += (perf_counter() - started) * 1000
            return output
        started = perf_counter()
        result = self._inference_masa(
            self.model,
            image,
            frame_id=frame_index,
            video_len=video_length,
            test_pipeline=measured_pipeline,
            det_bboxes=det_bboxes,
            det_labels=det_labels,
            fp16=self.config.fp16,
        )
        if self.config.device.startswith('cuda'):
            self._torch.cuda.synchronize()
        api_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        instances = result[0].pred_track_instances
        output = MasaRawTracks(
            bboxes_xyxy=instances.bboxes.detach().cpu().numpy(),
            scores=instances.scores.detach().cpu().numpy(),
            track_ids=instances.instances_id.detach().cpu().numpy(),
            label_ids=instances.labels.detach().cpu().numpy(),
        )
        self.last_timings_ms = {
            'masa_pipeline_ms': pipeline_ms,
            'masa_model_and_api_ms': api_ms - pipeline_ms,
            'masa_download_ms': (perf_counter() - started) * 1000,
        }
        return output


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


class MasaAssociator:
    """Convert official MASA output into stable package-level track contracts."""

    def __init__(self, runtime: MasaRuntime, *, source_iou_threshold: float = 0.5):
        if not 0.0 <= source_iou_threshold <= 1.0:
            raise ValueError("source_iou_threshold must be in [0, 1]")
        self.runtime = runtime
        self.source_iou_threshold = source_iou_threshold
        self._label_ids: dict[str, int] = {}

    def _label_id(self, label: str) -> int:
        if label not in self._label_ids:
            self._label_ids[label] = len(self._label_ids)
        return self._label_ids[label]

    def associate(
        self,
        image_bgr: np.ndarray,
        detections: Sequence[Detection2D],
        *,
        frame_index: int,
        video_length: int,
    ) -> list[Track2D]:
        items = list(detections)
        label_ids = np.asarray(
            [self._label_id(item.label) for item in items], dtype=np.int64
        )
        raw = self.runtime.infer(
            image_bgr,
            items,
            label_ids,
            frame_index=frame_index,
            video_length=video_length,
        )
        available = set(range(len(items)))
        tracks: list[Track2D] = []
        for box, score, track_id, label_id in zip(
            raw.bboxes_xyxy,
            raw.scores,
            raw.track_ids,
            raw.label_ids,
        ):
            if int(track_id) < 0:
                continue
            candidates = [
                index
                for index in available
                if label_ids[index] == int(label_id)
            ]
            if not candidates:
                continue
            source_index = max(
                candidates,
                key=lambda index: _bbox_iou(box, items[index].bbox_xyxy),
            )
            if _bbox_iou(box, items[source_index].bbox_xyxy) < self.source_iou_threshold:
                continue
            available.remove(source_index)
            source = items[source_index]
            tracks.append(
                Track2D(
                    track_id=int(track_id),
                    bbox_xyxy=tuple(float(value) for value in box),
                    label=source.label,
                    detection_score=source.score,
                    tracking_score=float(np.clip(score, 0.0, 1.0)),
                    source_detection_index=source_index,
                )
            )
        return tracks
