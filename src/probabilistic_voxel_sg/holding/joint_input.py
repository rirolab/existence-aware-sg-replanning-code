"""ROS-message-independent extraction of the configured gripper joint."""

from __future__ import annotations

import numpy as np


def named_joint_position(message, joint_name: str) -> float | None:
    """Return one finite named joint position, or ``None`` when unavailable."""
    names = tuple(getattr(message, "name", ()) or ())
    positions = tuple(getattr(message, "position", ()) or ())
    try:
        index = names.index(str(joint_name))
        value = float(positions[index])
    except (ValueError, IndexError, TypeError):
        return None
    return value if np.isfinite(value) else None
