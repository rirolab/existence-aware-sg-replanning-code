"""ROS-independent approximate timestamp matching for RGB-D observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RGBDMatch:
    rgb_index: int
    depth_index: int
    camera_info_index: int
    rgb_timestamp_ns: int
    depth_delta_ns: int
    camera_info_delta_ns: int


def _validated_timestamps(name: str, values: Sequence[int]) -> np.ndarray:
    timestamps = np.asarray(values, dtype=np.int64)
    if timestamps.ndim != 1:
        raise ValueError(f"{name} timestamps must be one-dimensional")
    if timestamps.size > 1 and (np.diff(timestamps) < 0).any():
        raise ValueError(f"{name} timestamps must be sorted")
    return timestamps


def _nearest_unused_index(
    timestamps: np.ndarray,
    reference_ns: int,
    first_unused_index: int,
) -> int:
    insertion = int(np.searchsorted(timestamps, reference_ns, side="left"))
    candidates = {
        max(first_unused_index, insertion - 1),
        max(first_unused_index, insertion),
    }
    valid = [index for index in candidates if index < timestamps.size]
    if not valid:
        return -1
    return min(valid, key=lambda index: (abs(int(timestamps[index]) - reference_ns), index))


def match_rgbd_timestamps(
    rgb_timestamps_ns: Sequence[int],
    depth_timestamps_ns: Sequence[int],
    camera_info_timestamps_ns: Sequence[int],
    *,
    max_delta_ns: int,
) -> list[RGBDMatch]:
    """Greedily build chronological, one-to-one RGB/depth/info matches."""

    rgb = _validated_timestamps("RGB", rgb_timestamps_ns)
    depth = _validated_timestamps("depth", depth_timestamps_ns)
    camera_info = _validated_timestamps("camera info", camera_info_timestamps_ns)
    maximum_delta = int(max_delta_ns)
    if maximum_delta < 0 or maximum_delta != max_delta_ns:
        raise ValueError("max_delta_ns must be a non-negative integer")

    matches: list[RGBDMatch] = []
    first_depth = 0
    first_camera_info = 0
    for rgb_index, timestamp in enumerate(rgb):
        reference = int(timestamp)
        depth_index = _nearest_unused_index(depth, reference, first_depth)
        info_index = _nearest_unused_index(camera_info, reference, first_camera_info)
        if depth_index < 0 or info_index < 0:
            continue
        depth_delta = int(depth[depth_index]) - reference
        info_delta = int(camera_info[info_index]) - reference
        if abs(depth_delta) > maximum_delta or abs(info_delta) > maximum_delta:
            continue
        matches.append(
            RGBDMatch(
                rgb_index=rgb_index,
                depth_index=depth_index,
                camera_info_index=info_index,
                rgb_timestamp_ns=reference,
                depth_delta_ns=depth_delta,
                camera_info_delta_ns=info_delta,
            )
        )
        first_depth = depth_index + 1
        first_camera_info = info_index + 1
    return matches
