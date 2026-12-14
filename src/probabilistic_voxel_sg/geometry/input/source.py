"""Runtime source boundary for synchronized RGB-D and pose packets."""

from __future__ import annotations

from typing import Protocol

from probabilistic_voxel_sg.core import RGBDFrame


class RGBDPoseSource(Protocol):
    """A pull-based source suitable for files, ROS adapters, or camera drivers."""

    def read(self) -> RGBDFrame | None:
        """Return the next synchronized frame or ``None`` after exhaustion."""
