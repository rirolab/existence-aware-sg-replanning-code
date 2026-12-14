"""Frame-time joint alignment and graph application for the shared evaluator."""
from collections import deque
from .contact_belief import ContactHoldingEvaluator
from .accumulating_belief import AccumulatingHoldingEvaluator


class LiveContactBridge:
    def __init__(self, config=None, *, accumulating_config=None):
        self.motion_history = deque(maxlen=3000)
        self.evaluator = (AccumulatingHoldingEvaluator(accumulating_config)
                          if accumulating_config is not None else ContactHoldingEvaluator(config))
        self.result = None

    def observe_motion(self, stamp_ns, snapshot):
        self.motion_history.append((stamp_ns, dict(snapshot)))

    def observe_candidates(self, stamp_ns, candidates):
        matched = next(((t, g) for t, g in reversed(self.motion_history) if t <= stamp_ns), None)
        gate = {} if matched is None else matched[1]
        fresh = matched is not None and stamp_ns - matched[0] <= 250_000_000
        belief = self.evaluator.observe_frame(dict(frame_stamp_ns=stamp_ns,
            gate=gate, candidates=candidates if fresh else []))
        self.result = dict(gate, **{key: value for key, value in belief.items() if key != 'candidates'})
        self.result['belief'] = belief
        self.result['joint_age_ms'] = None if matched is None else (stamp_ns - matched[0]) / 1e6
        self.result['joint_observation_fresh'] = fresh
        return self.result


def apply_held_relation(edges, held_id, gripper_id, probability, pending=()):
    blocked = set(pending)
    if held_id:
        blocked.add(held_id)
    result = [edge for edge in edges if edge.get('child') not in blocked and edge.get('parent') not in blocked]
    if held_id:
        result.append(dict(child=held_id, parent=gripper_id, relation='held_by',
                           score=probability, direct_parent_score=probability,
                           ambiguous=False, features={'source':'holding_belief'}))
    return result
