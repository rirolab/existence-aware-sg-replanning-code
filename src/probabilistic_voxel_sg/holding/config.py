"""PVSG-local configuration for the task2_10 holding decision."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .evaluator import HoldingEvaluatorConfig
from .contact_belief import ContactBeliefConfig
from .accumulating_belief import AccumulatingConfig


@dataclass(frozen=True)
class HoldingGateConfig:
    enabled: bool
    gripper_node_id: str
    joint_topic: str
    joint_name: str
    closed_direction: str
    motion: dict[str, float]
    wrist_input: dict[str, object]
    evaluator: HoldingEvaluatorConfig
    contact_belief: ContactBeliefConfig = field(default_factory=ContactBeliefConfig)
    belief_mode: str = 'contact'
    accumulating_belief: AccumulatingConfig = field(default_factory=AccumulatingConfig)


def load_holding_gate_config(path: str | Path) -> HoldingGateConfig:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - runtime dependency error
        raise ImportError("PyYAML is required for holding-gate configuration") from error
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    values = payload.get("holding_gate")
    if not isinstance(values, dict):
        raise ValueError("holding config must contain a holding_gate mapping")
    joint = values.get("joint")
    motion = values.get("motion")
    wrist_input = values.get("wrist_input")
    evaluator = values.get("evaluator")
    if not all(isinstance(item, dict) for item in (joint, motion, wrist_input, evaluator)):
        raise ValueError("holding gate joint, motion, wrist_input, evaluator must be mappings")
    direction = str(joint.get("closed_direction", "")).lower()
    if direction not in {"high", "low"}:
        raise ValueError("holding gate joint.closed_direction must be high or low")
    joint_topic = str(joint.get("topic", "")).strip()
    joint_name = str(joint.get("name", "")).strip()
    if not joint_topic or not joint_name:
        raise ValueError("holding gate joint topic and name must be non-empty")
    try:
        evaluator_config = HoldingEvaluatorConfig(**evaluator)
    except TypeError as error:
        raise ValueError("invalid holding gate evaluator values") from error
    thresholds = {key: float(value) for key, value in motion.items()}
    belief_mode = str(values.get('belief_mode', 'contact'))
    if belief_mode not in ('contact', 'accumulating'):
        raise ValueError('holding gate belief_mode must be contact or accumulating')
    if any(value <= 0.0 for value in thresholds.values()):
        raise ValueError("holding gate motion values must be positive")
    return HoldingGateConfig(
        enabled=bool(values.get("enabled", True)),
        gripper_node_id=str(values.get("gripper_node_id", "right_gripper")),
        joint_topic=joint_topic,
        joint_name=joint_name,
        closed_direction=direction,
        motion=thresholds,
        wrist_input=dict(wrist_input),
        evaluator=evaluator_config,
        contact_belief=ContactBeliefConfig(**dict(values.get("contact_belief") or {})),
        belief_mode=belief_mode,
        accumulating_belief=AccumulatingConfig(**dict(values.get('accumulating_belief') or {})),
    )
