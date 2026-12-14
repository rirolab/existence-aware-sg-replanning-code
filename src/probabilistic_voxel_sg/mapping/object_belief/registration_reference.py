"""Bounded candidate geometry, promoted together with its paired reference."""
from types import SimpleNamespace

import numpy as np

from ..submap import ObjectSubmap
from .object_anchor import StableAnchorTracker


class RegistrationReferenceBuffer:
    """Two trusted detections establish one stability transition.

    This is admission of a new identity, not refresh of an existing reference.
    Missing, held, contaminated or moving observations break the sequence.
    Only the current candidate cloud is retained in a voxel map; no RGB-D
    history is kept. The anchor owns the capture frame when admission succeeds.
    """

    def __init__(self, config, voxel_sizes):
        self.config = config
        self.voxel_sizes = voxel_sizes
        self.pending = {}

    def observe(self, update, records, frame, *, trusted_by_track_id):
        live = {c.candidate_id for c in update.candidates}
        promoted = {p.candidate_id: p for p in update.promotions}
        seen = set()
        result = {}
        for track_id, candidate_id in update.candidate_matches:
            seen.add(candidate_id)
            record = records.get(track_id)
            if not trusted_by_track_id.get(track_id, False) or record is None or record[1] is None:
                self.pending.pop(candidate_id, None)
                continue
            observation, cloud = record[:2]
            position = np.median(cloud.points_world, axis=0)
            pixels = int(np.count_nonzero(observation.mask))
            state = self.pending.get(candidate_id)
            if state is not None:
                tracker = state.tracker
                steady = (
                    tracker.last_position is not None
                    and frame.timestamp_s > tracker.last_timestamp
                    and np.linalg.norm(position - tracker.last_position) <= tracker.maximum_step_m
                    and np.linalg.norm(position - state.pose()[:3, 3]) <= tracker.maximum_step_m
                    and min(pixels, tracker.last_mask_pixels) / max(pixels, tracker.last_mask_pixels) >= tracker.minimum_mask_ratio
                )
                if not steady:
                    state = None
            if state is None:
                pose = np.eye(4)
                pose[:3, 3] = position
                state = SimpleNamespace(
                    object_id=f"candidate:{candidate_id}", label=observation.label,
                    last_track_id=track_id, pose=lambda p=pose: p,
                    submap=ObjectSubmap(f"candidate:{candidate_id}", observation.label,
                                       voxel_size_m=self.voxel_sizes[observation.label]),
                    tracker=StableAnchorTracker(
                        required_frames=2, maximum_step_m=self.config.anchor_maximum_step_m,
                        minimum_mask_ratio=self.config.anchor_minimum_mask_ratio,
                        maximum_missed_frames=self.config.anchor_maximum_missed_frames),
                )
                self.pending[candidate_id] = state
            state.last_track_id = track_id
            state.submap.integrate_surface(cloud.points_world, cloud.colors_rgb, state.pose(),
                                           sequence_id=update.frame_index)
            state.tracker.observe(state, frame, observation.mask, update.frame_index,
                                  trusted=True, measured_position=position,
                                  capture_allowed=candidate_id in promoted)
            if candidate_id in promoted:
                result[promoted[candidate_id].object_id] = state
        # A live candidate missing from this frame keeps its sequence only within
        # anchor_maximum_missed_frames (0: never across a missing frame); expired
        # or promoted candidates are dropped.
        for key, state in self.pending.items():
            if key in live and key not in seen:
                state.tracker.miss()
        self.pending = {k: v for k, v in self.pending.items()
                        if k in live and (k in seen or v.tracker.count > 0)}
        return result
