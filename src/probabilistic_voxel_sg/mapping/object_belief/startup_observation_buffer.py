"""Bounded read-only startup observations for later offline diagnostics.

This buffer creates no reference, object identity, normal label or calibration.
Startup track IDs belong to the calibration vocabulary and are provisional.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Iterable

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame


@dataclass(frozen=True)
class StartupBufferConfig:
    enabled: bool = False
    max_frames: int = 16
    max_memory_mb: float = 128.0

    def __post_init__(self):
        if isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int) or self.max_frames < 1:
            raise ValueError('startup max_frames must be a positive integer')
        if not math.isfinite(self.max_memory_mb) or self.max_memory_mb <= 0 or self.max_memory_mb*1024**2 < 1:
            raise ValueError('startup max_memory_mb must be finite and positive')


@dataclass(frozen=True)
class StartupObjectObservation:
    track_id: int
    label: str
    box_xyxy: tuple[float, float, float, float]
    detector_score: float
    tracking_score: float
    packed_mask: np.ndarray
    mask_shape: tuple[int, int]
    dino_feature: np.ndarray
    mask_pixels: int
    valid_depth_pixels: int

    def mask(self) -> np.ndarray:
        return np.unpackbits(self.packed_mask, count=math.prod(self.mask_shape)).reshape(self.mask_shape).astype(bool)


@dataclass(frozen=True)
class StartupFrame:
    frame: RGBDFrame
    frame_index: int
    observations: tuple[StartupObjectObservation, ...]
    packed_exclusion: np.ndarray
    detector_box_threshold: float | None

    @property
    def nbytes(self):
        return (self.frame.rgb.nbytes + self.frame.depth_m.nbytes
                + self.frame.pose.T_world_camera.nbytes + self.frame.intrinsics.matrix.nbytes
                + self.packed_exclusion.nbytes
                + sum(o.packed_mask.nbytes+o.dino_feature.nbytes+64+len(o.label.encode()) for o in self.observations))

    def exclusion_mask(self):
        return np.unpackbits(self.packed_exclusion, count=self.frame.depth_m.size).reshape(self.frame.depth_m.shape).astype(bool)


def _immutable(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


class StartupObservationBuffer:
    def __init__(self, config: StartupBufferConfig, movable_labels: Iterable[str]):
        self.config = config
        self.movable_labels = frozenset(movable_labels)
        self._frames = deque()
        self._memory_bytes = 0
        self._seen_frames = self._captured_frames = self._evicted_frames = self._oversized_frames = 0
        self._captured_counts = Counter()
        self._last_frame_index = -1
        self._state = 'capturing' if config.enabled else 'disabled'
        self._lock = Lock()
        self._thread = None
        self._export_manifest = None
        self._export_error = None

    def capture(self, frame: RGBDFrame, observations: Iterable[Any], *, frame_index: int,
                exclusion_mask: np.ndarray | None, detector_box_threshold: float | None = None) -> bool:
        # Disabled mode must not iterate observations or allocate image copies.
        if not self.config.enabled or self._state != 'capturing':
            return False
        if frame_index <= self._last_frame_index:
            return False
        mask_shape = frame.depth_m.shape
        excluded = np.zeros(mask_shape, bool) if exclusion_mask is None else np.asarray(exclusion_mask, dtype=bool)
        if excluded.shape != mask_shape:
            raise ValueError('startup exclusion mask must match RGB-D shape')
        if detector_box_threshold is not None and not math.isfinite(detector_box_threshold):
            raise ValueError('startup detector threshold must be finite')
        stored = []
        valid_depth = np.isfinite(frame.depth_m) & (frame.depth_m > 0) & ~excluded
        for observation in observations:
            if observation.label not in self.movable_labels:
                continue
            mask = np.asarray(observation.mask, dtype=bool)
            if mask.shape != mask_shape:
                raise ValueError('startup object mask must match RGB-D shape')
            box = tuple(float(value) for value in observation.box_xyxy)
            scores = (float(observation.detector_score), float(observation.tracking_score))
            feature = _immutable(observation.dino_feature, np.float32).reshape(-1)
            if len(box) != 4 or not all(math.isfinite(v) for v in (*box, *scores)) or not np.isfinite(feature).all():
                raise ValueError('startup object measurements must be finite')
            stored.append(StartupObjectObservation(
                int(observation.track_id), str(observation.label), box, *scores,
                _immutable(np.packbits(mask)), mask_shape, feature,
                int(mask.sum()), int(np.count_nonzero(mask & valid_depth)),
            ))
        record = StartupFrame(frame, int(frame_index), tuple(stored), _immutable(np.packbits(excluded)),
                              None if detector_box_threshold is None else float(detector_box_threshold))
        with self._lock:
            if self._state != 'capturing' or frame_index <= self._last_frame_index:
                return False
            self._last_frame_index = frame_index
            self._seen_frames += 1
            self._captured_counts.update(o.label for o in stored)
            if not stored:
                return False
            if record.nbytes > self.config.max_memory_mb*1024**2:
                self._oversized_frames += 1
                return False
            self._captured_frames += 1
            self._frames.append(record)
            self._memory_bytes += record.nbytes
            while len(self._frames) > self.config.max_frames or self._memory_bytes > self.config.max_memory_mb*1024**2:
                self._memory_bytes -= self._frames.popleft().nbytes
                self._evicted_frames += 1
        return True

    def records(self) -> tuple[StartupFrame, ...]:
        with self._lock:
            return tuple(self._frames)

    def status(self) -> dict:
        with self._lock:
            counts = Counter()
            valid_counts = Counter()
            pixels = Counter()
            valid_pixels = Counter()
            for record in self._frames:
                for observation in record.observations:
                    counts[observation.label] += 1
                    valid_counts[observation.label] += int(observation.valid_depth_pixels > 0)
                    pixels[observation.label] += observation.mask_pixels
                    valid_pixels[observation.label] += observation.valid_depth_pixels
            return {
                'enabled': self.config.enabled, 'state': self._state,
                'max_frames': self.config.max_frames, 'max_memory_mb': self.config.max_memory_mb,
                'frames_seen': self._seen_frames, 'frames_captured': self._captured_frames,
                'frames_retained': len(self._frames), 'frames_evicted': self._evicted_frames,
                'frames_rejected_oversize': self._oversized_frames, 'memory_bytes': self._memory_bytes,
                'first_timestamp_s': self._frames[0].frame.timestamp_s if self._frames else None,
                'last_timestamp_s': self._frames[-1].frame.timestamp_s if self._frames else None,
                'labels': {label: {'observations_seen': self._captured_counts[label],
                                  'observations_retained': counts[label],
                                  'observations_with_valid_depth': valid_counts[label],
                                  'mask_pixels': pixels[label], 'valid_depth_pixels': valid_pixels[label]}
                           for label in sorted(self._captured_counts)},
                'export_manifest': self._export_manifest, 'export_error': self._export_error,
                'ground_truth': 'unverified', 'fit_status': 'not_fitted',
                'identity_policy': 'provisional_calibration_tracks',
            }

    def finish(self, directory: str | Path, *, metadata: dict | None = None):
        """Seal at workspace READY and export on a separate I/O thread once."""
        with self._lock:
            if not self.config.enabled or self._state != 'capturing':
                return
            self._state = 'exporting'
            records = tuple(self._frames)
            self._thread = Thread(target=self._export, args=(Path(directory), records, dict(metadata or {})),
                                  name='pvsg-startup-observation-export', daemon=True)
            self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def _export(self, directory: Path, records: tuple[StartupFrame, ...], metadata: dict):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            entries = []
            for record in records:
                path = directory/f'frame_{record.frame_index:06d}.npz'
                temporary = path.with_name('.'+path.name+'.tmp')
                objects = record.observations
                with temporary.open('wb') as stream:
                    np.savez_compressed(
                        stream, schema_version=np.int64(1), rgb=record.frame.rgb, depth_m=record.frame.depth_m,
                        K=record.frame.intrinsics.matrix, T_world_camera=record.frame.pose.T_world_camera,
                        timestamp_s=record.frame.timestamp_s, frame_id=record.frame.frame_id,
                        frame_index=record.frame_index, labels=np.asarray([o.label for o in objects]),
                        provisional_track_ids=np.asarray([o.track_id for o in objects], dtype=np.int64),
                        boxes_xyxy=np.asarray([o.box_xyxy for o in objects]),
                        detector_scores=np.asarray([o.detector_score for o in objects]),
                        tracking_scores=np.asarray([o.tracking_score for o in objects]),
                        masks_packed=np.stack([o.packed_mask for o in objects]),
                        mask_shape=np.asarray(record.frame.depth_m.shape),
                        exclusion_packed=record.packed_exclusion,
                        features_flat=np.concatenate([o.dino_feature for o in objects]),
                        feature_lengths=np.asarray([o.dino_feature.size for o in objects]),
                        mask_pixels=np.asarray([o.mask_pixels for o in objects]),
                        valid_depth_pixels=np.asarray([o.valid_depth_pixels for o in objects]),
                        detector_box_threshold=np.asarray(record.detector_box_threshold if record.detector_box_threshold is not None else np.nan),
                    )
                temporary.replace(path)
                entries.append({'path': path.name, 'frame_index': record.frame_index,
                                'timestamp_s': record.frame.timestamp_s, 'labels': [o.label for o in objects]})
            manifest = {'schema_version': 1, 'purpose': 'startup_observation_diagnostics',
                        'change_free': False, 'ground_truth': 'unverified', 'fit_status': 'not_fitted',
                        'track_ids_provisional': True, 'frames': entries, 'metadata': metadata,
                        'buffer_summary': {**self.status(), 'state': 'exported', 'export_manifest': str(directory/'manifest.json')}}
            path = directory/'manifest.json'
            temporary = directory/'.manifest.json.tmp'
            temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
            temporary.replace(path)
            with self._lock:
                self._export_manifest = str(path)
                self._state = 'exported'
        except Exception as error:
            with self._lock:
                self._export_error = f'{type(error).__name__}: {error}'
                self._state = 'export_failed'


def load_startup_frame(path: str | Path) -> StartupFrame:
    """Read diagnostic data without creating registered identities or labels."""
    with np.load(path, allow_pickle=False) as data:
        if int(data['schema_version']) != 1:
            raise ValueError('unsupported startup observation schema')
        rgb = data['rgb']
        shape = tuple(int(v) for v in data['mask_shape'])
        frame = RGBDFrame(rgb, data['depth_m'], CameraIntrinsics.from_matrix(data['K'], width=rgb.shape[1], height=rgb.shape[0]),
                          CameraPose(data['T_world_camera']), float(data['timestamp_s']), str(data['frame_id'].item()))
        observations = []
        feature_offset = 0
        for index, label in enumerate(data['labels']):
            length = int(data['feature_lengths'][index])
            feature = data['features_flat'][feature_offset:feature_offset+length]
            feature_offset += length
            observations.append(StartupObjectObservation(
                int(data['provisional_track_ids'][index]), str(label), tuple(data['boxes_xyxy'][index]),
                float(data['detector_scores'][index]), float(data['tracking_scores'][index]),
                _immutable(data['masks_packed'][index]), shape, _immutable(feature),
                int(data['mask_pixels'][index]), int(data['valid_depth_pixels'][index]),
            ))
        threshold = float(data['detector_box_threshold'])
        return StartupFrame(frame, int(data['frame_index']), tuple(observations),
                            _immutable(data['exclusion_packed']), threshold if math.isfinite(threshold) else None)
