"""Shared graph membership contract for runtime, web and planning.

Retirement wins over all probability/active fields. New runtime snapshots carry
scene_graph_active; probability is only a compatibility fallback for old inputs.
"""

from math import exp
from typing import Mapping

ACTIVE_EXISTENCE_PROBABILITY = 0.7


def scene_graph_active(record: Mapping[str, object],
                       threshold: float = ACTIVE_EXISTENCE_PROBABILITY) -> bool:
    if record.get("fixed_identity") or record.get("role") in {
        "structural", "stateful_structural"
    }:
        return True
    if record.get("geometry_lifecycle") == "retired" or record.get("archived"):
        return False
    explicit = record.get("scene_graph_active")
    if isinstance(explicit, bool):
        return explicit
    probability = record.get("existence_probability")
    if probability is None:
        log_odds = record.get("existence_log_odds")
        if log_odds is None:
            return True
        probability = 1.0 / (1.0 + exp(-max(-700., float(log_odds))))
    try:
        return float(probability) >= threshold
    except (TypeError, ValueError) as error:
        raise ValueError("existence_probability must be numeric") from error
