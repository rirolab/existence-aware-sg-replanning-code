"""Shared online/offline jaw-and-motion belief. Scores are not calibrated posteriors."""
from dataclasses import dataclass, asdict
from math import exp
import numpy as np


@dataclass(frozen=True)
class ContactBeliefConfig:
    window_s: float = 1.5
    min_wrist_motion_m: float = .01
    min_object_motion_m: float = .005
    relative_tolerance_m: float = .03
    overlap_saturation: float = .15
    min_jaw_overlap: float = .15
    confirm_probability: float = .65
    confirm_margin: float = .10


class ContactHoldingEvaluator:
    def __init__(self, config=None):
        self.config = config or ContactBeliefConfig()
        self.history = {}
        self.episode = None
        self.held = None
        self.held_label = None
        self.last_stamp = None
        self.result = {}

    def observe_frame(self, frame):
        stamp = int(frame['frame_stamp_ns'])
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return self.result
        self.last_stamp = stamp
        gate = frame.get('gate') or {}
        episode = gate.get('active_event_id')
        released = None
        if episode != self.episode:
            released = self.held
            self.held = self.held_label = None
            # Preserve only short idle context, never a prior held episode.
            if self.episode is not None:
                self.history.clear()
            self.episode = episode
        cutoff = stamp - int(self.config.window_s * 1e9)
        self.history = {key: [item for item in values if item[0] >= cutoff]
                        for key, values in self.history.items()}
        rows = []
        for candidate in frame.get('candidates') or []:
            geom = candidate.get('grasp_geometry') or {}
            if not geom.get('available'):
                continue
            obj = str(candidate['object_id'])
            world = np.asarray(geom['object_world_m'], float)
            wrist = np.asarray(geom['wrist_world_m'], float)
            relative = np.asarray(geom['object_wrist_m'], float)
            if not all(a.shape == (3,) and np.isfinite(a).all() for a in (world, wrist, relative)):
                continue
            history = self.history.setdefault(obj, [])
            raw_jaw = float(np.clip(geom['jaw_overlap_ratio'], 0, 1))
            raw_oak = float(np.clip((candidate.get('oak') or {}).get('gripper_overlap_ratio', 0), 0, 1))
            # A rim/handle grasp covers a fraction of a large object. Do not
            # demand that its entire silhouette fit inside the fingers.
            jaw = float(np.clip(max(raw_jaw, raw_oak) / self.config.overlap_saturation, 0, 1))
            carry = 0.
            displacement = object_motion = relative_motion = 0.
            if history:
                reference = history[0]
                displacement = float(np.linalg.norm(wrist - reference[3]))
                object_motion = float(np.linalg.norm(world - reference[2]))
                relative_motion = float(np.linalg.norm(relative - reference[4]))
                if displacement >= self.config.min_wrist_motion_m and object_motion >= self.config.min_object_motion_m:
                    carry = float(np.clip(1 - relative_motion / self.config.relative_tolerance_m, 0, 1))
            # Recent jaw support survives brief flicker, not indefinitely.
            jaw_support = max([jaw] + [item[1] for item in history])
            score = .6 * jaw_support + .4 * carry
            probability = 1 / (1 + exp(-6 * (score - .5))) if episode else 0.
            rows.append(dict(object_id=obj, label=candidate.get('label', obj),
                held_probability=probability, jaw_overlap=jaw,
                raw_jaw_overlap=raw_jaw, raw_oak_overlap=raw_oak,
                recent_jaw_overlap=jaw_support, carry_evidence=carry,
                wrist_motion_m=displacement, object_motion_m=object_motion,
                relative_motion_m=relative_motion))
            history.append((stamp, jaw, world, wrist, relative))
        rows.sort(key=lambda row: (-row['held_probability'], row['object_id']))
        top = rows[0] if rows else None
        margin = top['held_probability'] - (rows[1]['held_probability'] if len(rows) > 1 else 0) if top else 0.
        if (episode and self.held is None and gate.get('motion_state') == 'SETTLED' and top
                and top['recent_jaw_overlap'] >= self.config.min_jaw_overlap
                and top['carry_evidence'] > 0
                and top['held_probability'] >= self.config.confirm_probability
                and margin >= self.config.confirm_margin):
            self.held, self.held_label = top['object_id'], top['label']
        self.result = dict(episode_id=episode, active_event_id=episode,
            state='HELD' if self.held else ('CANDIDATE' if episode else 'EMPTY'),
            selected_object_id=self.held, confirmed_object_id=self.held,
            held_object_id=self.held, held_object_label=self.held_label,
            pose_update_gate_open=self.held is not None,
            release_settled_object_id=released,
            held_probability=next((r['held_probability'] for r in rows if r['object_id']==self.held), 0.),
            anything_held_probability=top['held_probability'] if top else 0.,
            candidates=rows, confirmation_margin=margin,
            calibration='heuristic_jaw_motion_v1_not_calibrated', thresholds=asdict(self.config))
        return self.result
