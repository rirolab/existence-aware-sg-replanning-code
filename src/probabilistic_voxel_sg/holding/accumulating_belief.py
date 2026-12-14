"""Experimental offline log-odds accumulation; not a calibrated posterior."""
from dataclasses import dataclass, asdict
from math import exp, log
import numpy as np


@dataclass(frozen=True)
class AccumulatingConfig:
    prior: float = .10
    contact_rate: float = .30
    carry_rate: float = 2.0
    contradiction_rate: float = 2.5
    use_separating_evidence: bool = True
    relaxation_s: float = 4.0
    # Default preserves replay of historical logs without this field.
    enable_relaxation: bool = True
    max_observation_gap_s: float = 1.5
    max_credit_s: float = .75
    overlap_saturation: float = .15
    motion_scale_m: float = .01
    relative_tolerance_m: float = .03
    confirm_probability: float = .80
    confirm_margin: float = .15
    use_surface_proximity: bool = True
    candidate_motion_mode: bool = False
    candidate_pre_s: float = 3.0
    candidate_post_s: float = 3.0
    candidate_contact_min: float = .1
    candidate_distance_m: float = .10
    reopen_candidates_on_reclose: bool = False


def clip(value):
    return float(np.clip(value, 0, 1))


class AccumulatingHoldingEvaluator:
    def __init__(self, config=None):
        self.config = config or AccumulatingConfig()
        c = self.config
        if not 0 < c.prior < 1 or not 0 < c.confirm_probability < 1:
            raise ValueError('Probabilities must lie strictly between zero and one')
        if any(getattr(c, name) <= 0 for name in ('relaxation_s', 'max_observation_gap_s',
                'max_credit_s', 'overlap_saturation', 'motion_scale_m', 'relative_tolerance_m',
                'candidate_pre_s', 'candidate_post_s')):
            raise ValueError('Time and distance scales must be positive')
        if not 0 < c.candidate_contact_min <= 1:
            raise ValueError('Candidate contact threshold must be in (0, 1]')
        if not np.isfinite(c.candidate_distance_m) or c.candidate_distance_m < 0:
            raise ValueError('Candidate distance must be finite and nonnegative')
        self.prior_log = log(c.prior / (1-c.prior))
        self.episode = None
        self.states = {}
        self.previous = {}
        self.last_stamp = None
        self.held = None
        self.result = {}
        # Candidate identity is intentionally separate from held probability.
        # It survives an open interval so a following close can start from the
        # objects seen near the gripper, without treating them as held yet.
        self.candidate_seen = {}
        self.admitted = set()
        self.episode_start = None
        self.last_motion_state = None
        self.pending_release = None

    def observe_frame(self, frame):
        stamp = int(frame['frame_stamp_ns'])
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return self.result
        dt = 0. if self.last_stamp is None else (stamp-self.last_stamp)/1e9
        self.last_stamp = stamp
        gate = frame.get('gate') or {}
        episode = gate.get('active_event_id')
        motion_state = gate.get('motion_state')
        previous_motion_state = self.last_motion_state
        resumed = (episode is not None and episode == self.episode
                   and previous_motion_state == 'OPENING' and motion_state == 'CLOSING')
        self.last_motion_state = motion_state
        released = None
        c = self.config

        # An opening gripper cannot be holding an object for graph purposes.
        # Suspend graph output, but preserve evidence within this attempt.
        # Break motion pairs so opening movement cannot earn later credit.
        if motion_state == 'OPENING' and previous_motion_state != 'OPENING':
            self.pending_release = self.held or self.pending_release
            self.held = None
            self.previous = {}

        episode_changed = episode != self.episode
        if episode_changed:
            released = self.pending_release or self.held
            self.held = None
            self.states = {}
            if self.episode is not None:
                self.previous = {}
            self.admitted = set()
            self.episode_start = stamp if episode else None
            if episode is None:
                self.pending_release = None
                self.candidate_seen = {}
            self.episode = episode

        # Only a new attempt resets belief. Partial re-closing keeps evidence.
        starting_grasp = (episode is not None and motion_state == 'CLOSING' and (
            episode_changed or previous_motion_state in (None, 'IDLE')))
        if starting_grasp:
            self.states = {}
            self.previous = {}
            self.held = None
            self.episode_start = stamp
            self.admitted = {o for o,t in self.candidate_seen.items()
                             if 0 <= (stamp-t)/1e9 <= c.candidate_pre_s}
            self.candidate_seen = {}

        if resumed:
            self.previous = {}
            self.episode_start = stamp
            self.admitted.update(o for o,t in self.candidate_seen.items()
                                 if 0 <= (stamp-t)/1e9 <= c.candidate_pre_s)

        evaluating = episode is not None and motion_state in ('CLOSING', 'SETTLED')
        deltas = {obj: dict(relaxation_delta=0., positive_delta=0., negative_delta=0.,
                            observation_available=False) for obj in self.states}
        if evaluating:
            for obj, state in self.states.items():
                old = state['log_odds']
                if c.enable_relaxation and not resumed:
                    state['log_odds'] = self.prior_log + (old-self.prior_log)*exp(-dt/c.relaxation_s)
                deltas[obj] = dict(relaxation_delta=state['log_odds']-old,
                                   positive_delta=0., negative_delta=0., observation_available=False)
        for raw in frame.get('candidates') or []:
            obj = str(raw['object_id'])
            mapped = raw.get('map_projection') or {}
            map_overlap = clip(max(mapped.get('jaw_overlap_ratio', 0),
                                   mapped.get('finger_overlap_ratio', 0)))
            # A stored map is a geometric prediction, not an independent
            # detector.  It may be sparse for a thin bowl, so it is retained
            # as weak contact evidence once the object was admitted before
            # closing; it must never create a late candidate by itself.
            map_contact = clip(map_overlap / c.overlap_saturation)
            map_support = (mapped.get('available') and
                           map_overlap >= c.candidate_contact_min*c.overlap_saturation)
            oak = clip((raw.get('oak') or {}).get('gripper_overlap_ratio',0))
            oak_support = oak >= c.candidate_contact_min
            if c.candidate_motion_mode and (map_support or oak_support):
                self.candidate_seen[obj] = stamp
                if evaluating and (stamp-self.episode_start)/1e9 <= c.candidate_post_s:
                    self.admitted.add(obj)
            g = raw.get('grasp_geometry') or {}
            if not g.get('available'):
                if not (evaluating and obj in self.admitted and map_support):
                    continue
                state = self.states.setdefault(
                    obj, dict(label=raw.get('label', obj), log_odds=self.prior_log)
                )
                state['candidate_admitted'] = True
                evidence = deltas.setdefault(
                    obj, dict(relaxation_delta=0., positive_delta=0., negative_delta=0.)
                )
                credit = min(dt, c.max_credit_s)
                positive = credit * c.contact_rate * map_contact
                state['log_odds'] = float(np.clip(state['log_odds'] + positive, -6, 6))
                evidence.update(
                    observation_available=True,
                    positive_delta=positive,
                    contact=map_contact,
                    map_contact=map_contact,
                    map_overlap_ratio=map_overlap,
                    map_contact_delta=positive,
                    contact_delta=positive,
                    carry_delta=0., carry=0., left_behind=0., separating=0.,
                    credit_s=credit,
                    current_candidate_support=True,
                    current_motion_support=True,
                    source='stored_map_projection_only',
                )
                continue
            vectors = [np.asarray(g.get(key), float) for key in
                       ('object_world_m', 'wrist_world_m', 'object_wrist_m')]
            if any(v.shape != (3,) or not np.isfinite(v).all() for v in vectors):
                continue
            world, wrist, relative = vectors
            jaw = clip(g.get('jaw_overlap_ratio',0))
            distance = g.get('inner_finger_surface_distance_m')
            proximity = clip(1-float(distance)/.02) if distance is not None and np.isfinite(distance) and distance >= 0 else 0.
            contact = max(clip(max(jaw,oak)/c.overlap_saturation),
                          map_contact,
                          proximity if c.use_surface_proximity else 0.)
            near_candidate = (c.candidate_motion_mode and c.candidate_distance_m > 0
                and distance is not None and np.isfinite(distance)
                and 0 <= distance <= c.candidate_distance_m)
            # A 10 cm distance is deliberately permissive for the candidate
            # list (e.g. a bowl held at its rim), but is not contact evidence.
            # Current contact remains a separate positive signal. Once admitted,
            # an object can earn OAK motion credit without ongoing overlap:
            # its saved map can stay behind while a thin rim is carried away.
            current_motion_support = map_support or contact >= c.candidate_contact_min
            current_candidate_support = current_motion_support or near_candidate
            if current_candidate_support:
                self.candidate_seen[obj] = stamp
                if evaluating and (stamp-self.episode_start)/1e9 <= c.candidate_post_s:
                    self.admitted.add(obj)
            if not evaluating:
                continue
            prior = self.previous.get(obj)
            # Adjacent, nonoverlapping observation intervals only. No rolling
            # maximum or repeated credit for one favorable old measurement.
            self.previous[obj] = (stamp, world, wrist, relative)
            state = self.states.setdefault(obj, dict(label=raw.get('label',obj), log_odds=self.prior_log))
            state['candidate_admitted'] = not c.candidate_motion_mode or obj in self.admitted
            evidence = deltas.setdefault(obj, dict(relaxation_delta=0., positive_delta=0., negative_delta=0.))
            evidence['observation_available'] = True
            if prior is None:
                continue
            elapsed = (stamp-prior[0])/1e9
            if not 0 < elapsed <= c.max_observation_gap_s:
                continue
            grip_move = float(np.linalg.norm(wrist-prior[2]))
            obj_move = float(np.linalg.norm(world-prior[1]))
            rel_move = float(np.linalg.norm(relative-prior[3]))
            motion = clip(grip_move/c.motion_scale_m)
            carry = motion * clip(obj_move/c.motion_scale_m) * clip(1-rel_move/c.relative_tolerance_m)
            left_behind = motion * clip(1-obj_move/c.motion_scale_m)
            separating = motion * clip((np.linalg.norm(relative)-np.linalg.norm(prior[3]))/c.relative_tolerance_m)
            direction_agreement = magnitude_agreement = 0.
            if c.candidate_motion_mode:
                # Compare object and wrist displacement over the SAME interval.
                # A joint turn or reversal remains evidence; a large object-only
                # depth jump gets reduced credit through magnitude agreement.
                if grip_move > 0 and obj_move > 0:
                    direction_agreement = clip(float(np.dot(
                        world-prior[1], wrist-prior[2])) / (obj_move*grip_move))
                    magnitude_agreement = min(obj_move, grip_move)/max(obj_move, grip_move)
                carry = (motion * clip(obj_move/c.motion_scale_m)
                         * direction_agreement * magnitude_agreement)
                separating = 0.
                # Restrict motion to the pre/post-close candidate set, but do
                # not erase its observation history when contact disappears.
                if obj not in self.admitted:
                    carry = left_behind = contact = 0.
            credit = min(elapsed, dt, c.max_credit_s)
            positive = credit*(c.contact_rate*contact+c.carry_rate*carry)
            negative = credit*c.contradiction_rate*max(left_behind,
                separating if c.use_separating_evidence else 0.)
            state['log_odds'] = float(np.clip(state['log_odds']+positive-negative,-6,6))
            evidence.update(positive_delta=positive,negative_delta=negative,contact=contact,
                overlap_contact=clip(max(jaw,oak)/c.overlap_saturation),
                map_contact=map_contact, map_overlap_ratio=map_overlap,
                surface_proximity=proximity,
                contact_delta=credit*c.contact_rate*contact,carry_delta=credit*c.carry_rate*carry,
                carry=carry,left_behind=left_behind,separating=separating,credit_s=credit,
                direction_agreement=direction_agreement,magnitude_agreement=magnitude_agreement,
                wrist_motion_m=grip_move,object_motion_m=obj_move,relative_motion_m=rel_move,
                surface_proximity_available=distance is not None,
                current_candidate_support=current_candidate_support,
                current_motion_support=current_motion_support)
        rows = [dict(object_id=obj, **state, held_probability=1/(1+exp(-state['log_odds'])),
                     **deltas[obj]) for obj,state in self.states.items()]
        rows.sort(key=lambda r:(-r['held_probability'],r['object_id']))
        margin = rows[0]['held_probability']-(rows[1]['held_probability'] if len(rows)>1 else 0.) if rows else 0.
        # No separate contact/carry threshold: only accumulated confidence and
        # identity separation decide. Fresh observation prevents stale locking.
        if (self.held is None and evaluating and gate.get('motion_state')=='SETTLED' and rows
                and rows[0]['observation_available'] and rows[0]['held_probability']>=c.confirm_probability
                and rows[0]['candidate_admitted']
                and margin>=c.confirm_margin):
            self.held = rows[0]['object_id']
        held_row = next((r for r in rows if r['object_id'] == self.held), None)
        self.result = dict(episode_id=episode, active_event_id=episode, confirmed_object_id=self.held,
            selected_object_id=self.held, held_object_id=self.held,
            held_object_label=held_row['label'] if held_row else None,
            held_probability=held_row['held_probability'] if held_row else 0.,
            anything_held_probability=rows[0]['held_probability'] if rows else 0.,
            pose_update_gate_open=self.held is not None,
            suspended_object_id=self.pending_release if episode else None,
            release_settled_object_id=released, candidates=rows, confirmation_margin=margin,
            state='HELD' if self.held else ('CANDIDATE' if episode else 'EMPTY'),
            calibration='experimental_accumulated_log_odds_not_calibrated', thresholds=asdict(c))
        return self.result
