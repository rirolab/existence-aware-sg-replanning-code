"""Persistent object lifecycle derived from existence log-odds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class ObjectLifecycleCode(IntEnum):
    ACTIVE = 1
    UNCERTAIN = 2
    DELETED = 3


@dataclass(frozen=True)
class ObjectLifecycleTimeline:
    states: np.ndarray
    association_attached: np.ndarray
    render_opacity: np.ndarray


def lifecycle_from_log_odds(
    log_odds: np.ndarray,
    *,
    uncertain_log_odds: float = 0.0,
    dead_log_odds: float = -2.2,
    maximum_log_odds: float = 4.6,
) -> ObjectLifecycleTimeline:
    values = np.asarray(log_odds, dtype=np.float32)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("log_odds must be a finite vector")
    if not dead_log_odds < uncertain_log_odds <= maximum_log_odds:
        raise ValueError("lifecycle thresholds must be strictly ordered")
    states = np.full(len(values), int(ObjectLifecycleCode.ACTIVE), dtype=np.uint8)
    uncertain = (values < uncertain_log_odds) & (values >= dead_log_odds)
    deleted = values < dead_log_odds
    states[uncertain] = int(ObjectLifecycleCode.UNCERTAIN)
    states[deleted] = int(ObjectLifecycleCode.DELETED)
    attached = ~deleted
    opacity = np.clip(
        (values - dead_log_odds) / (maximum_log_odds - dead_log_odds),
        0.0,
        1.0,
    ).astype(np.float32)
    opacity[deleted] = 0.0
    return ObjectLifecycleTimeline(
        states=states,
        association_attached=attached,
        render_opacity=opacity,
    )
