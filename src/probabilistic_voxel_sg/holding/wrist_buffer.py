"""Small timestamped buffer for wrist RGB-D samples."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WristRGBDSample:
    stamp_ns: int
    rgb_message: Any
    depth_message: Any


class WristRGBDBuffer:
    """Choose the wrist sample nearest to an OAK frame, never merely latest."""

    def __init__(self, max_samples: int = 180):
        if int(max_samples) <= 0:
            raise ValueError("max_samples must be positive")
        self._samples: deque[WristRGBDSample] = deque(maxlen=int(max_samples))

    def add(self, rgb_message: Any, depth_message: Any) -> None:
        stamp = rgb_message.header.stamp
        stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        if stamp_ns <= 0:
            return
        self._samples.append(WristRGBDSample(stamp_ns, rgb_message, depth_message))

    def nearest(self, stamp_ns: int, *, max_age_ns: int) -> WristRGBDSample | None:
        if int(max_age_ns) < 0:
            raise ValueError("max_age_ns must be non-negative")
        if not self._samples:
            return None
        target = int(stamp_ns)
        sample = min(self._samples, key=lambda item: abs(item.stamp_ns - target))
        return sample if abs(sample.stamp_ns - target) <= int(max_age_ns) else None
