"""Paired map/pose/image references, never updated by missing observations.

Stability gates are operational assumptions, not a change-free classifier.
The capture frame cannot calibrate its own reference.
"""
from dataclasses import dataclass, replace
import copy
import numpy as np

from .reference_snapshot import MaskRGBReference, RGBReferenceFrame


@dataclass(frozen=True)
class ObjectAnchor:
    snapshot: object
    pose: np.ndarray
    image: MaskRGBReference
    timestamp_s: float

    @classmethod
    def capture(cls, item, frame, mask, frame_index, *, retain_depth=True):
        # Own the arrays; neither fusion nor caller buffer reuse can mutate them.
        pose = item.pose().copy()
        reference_frame = (copy.deepcopy(frame) if retain_depth else RGBReferenceFrame(
            frame.rgb, copy.deepcopy(frame.intrinsics), copy.deepcopy(frame.pose),
            frame.timestamp_s, frame.frame_id))
        image = MaskRGBReference(item.object_id, item.label, item.last_track_id,
            frame_index, int(round(frame.timestamp_s*1e9)), reference_frame,
            np.asarray(mask, dtype=bool).copy())
        return cls(replace(copy.deepcopy(item.submap.snapshot()), object_id=item.object_id), pose, image, frame.timestamp_s)


class StableAnchorTracker:
    def __init__(self, *, required_frames=3, maximum_step_m=.01, minimum_mask_ratio=.8,
                 retain_depth=True, maximum_missed_frames=0):
        self.required_frames = required_frames
        self.maximum_missed_frames = int(maximum_missed_frames)
        self.missed = 0
        self.maximum_step_m = maximum_step_m
        self.minimum_mask_ratio = minimum_mask_ratio
        self.retain_depth = retain_depth
        self.last_position = None
        self.last_timestamp = None
        self.last_mask_pixels = None
        self.count = 0
        self.anchor = None
        self.last_rejection = 'not_observed'
        self.needs_calibration = False
        self.refresh_requested = False

    def pause(self):
        # A gap/holding breaks consecutive stability, but keeps the anchor.
        self.last_position = self.last_timestamp = self.last_mask_pixels = None
        self.count = 0
        self.missed = 0

    def miss(self):
        """A processed frame without a detection of this object.

        Up to ``maximum_missed_frames`` such gaps keep the stability count; the
        next observation is still compared with the last one (step and mask
        ratio). Untrusted, held or invalid observations still ``pause``.
        """
        self.missed += 1
        if self.missed > self.maximum_missed_frames:
            self.pause()
        self.last_rejection = 'not_observed'

    def observe(self, item, frame, mask, frame_index, *, trusted, measured_position,
                capture_allowed=True):
        if not trusted or measured_position is None:
            self.pause()
            self.last_rejection = 'untrusted_observation'
            return False
        position = np.asarray(measured_position, dtype=float)
        pixels = int(np.count_nonzero(mask))
        if (not np.isfinite(position).all() or not pixels
                or frame.timestamp_s <= (self.last_timestamp if self.last_timestamp is not None else -np.inf)):
            self.pause()
            self.last_rejection = 'invalid_or_repeated_observation'
            return False
        if np.linalg.norm(position-item.pose()[:3,3]) > self.maximum_step_m:
            self.pause()
            self.last_rejection = 'pose_measurement_mismatch'
            self.needs_calibration = True
            return False
        steady = (self.last_position is not None
                  and np.linalg.norm(position-self.last_position) <= self.maximum_step_m
                  and min(pixels,self.last_mask_pixels)/max(pixels,self.last_mask_pixels) >= self.minimum_mask_ratio)
        self.count = self.count+1 if steady else 1
        self.missed = 0
        self.last_position, self.last_timestamp, self.last_mask_pixels = position.copy(), frame.timestamp_s, pixels
        moved = self.anchor is not None and np.linalg.norm(item.pose()[:3,3]-self.anchor.pose[:3,3]) > self.maximum_step_m
        if moved:
            self.needs_calibration = True
        if self.count < self.required_frames:
            self.last_rejection = 'waiting_stability'
            return False
        if not capture_allowed:
            self.last_rejection = 'waiting_registration'
            return False
        if self.anchor is None or moved or self.refresh_requested:
            if item.submap.snapshot().voxel_count == 0:
                self.last_rejection = 'empty_map'
                return False
            if self.retain_depth:
                self.anchor = ObjectAnchor.capture(item,frame,mask,frame_index)
            else:
                self.anchor = ObjectAnchor.capture(item,frame,mask,frame_index,retain_depth=False)
            self.needs_calibration = True
            self.refresh_requested = False
            self.last_rejection = 'captured'
            return True
        self.last_rejection = 'stable_existing_anchor'
        return False
