"""Event-driven gripper joint segmentation used by the PVSG holding gate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GripperMotionSample:
    stamp_ns: int
    position_rad: float
    velocity_rad_s: float
    closure_velocity_rad_s: float
    state: str
    closure_delta_rad: float


class GripperMotionEventDetector:
    """Port of the task2_10 close/settle/release joint-state decision."""

    VALID_DIRECTIONS = {"high": 1.0, "low": -1.0}

    def __init__(
        self,
        *,
        closed_direction: str,
        velocity_window_sec: float = 0.15,
        start_velocity_rad_s: float = 0.08,
        start_confirm_sec: float = 0.08,
        min_close_delta_rad: float = 0.04,
        settle_velocity_rad_s: float = 0.025,
        settle_sec: float = 0.30,
        hold_position_tolerance_rad: float = 0.025,
        hold_confirm_sec: float = 0.50,
        open_velocity_rad_s: float = 0.08,
        min_open_delta_rad: float = 0.08,
        open_position_threshold_rad: float = 0.30,
        max_close_duration_sec: float = 5.0,
        rewind_sec: float = 1.0,
    ):
        direction = str(closed_direction).lower()
        if direction not in self.VALID_DIRECTIONS:
            raise ValueError("closed_direction must be high or low")
        values = (
            velocity_window_sec,
            start_velocity_rad_s,
            start_confirm_sec,
            min_close_delta_rad,
            settle_velocity_rad_s,
            settle_sec,
            hold_position_tolerance_rad,
            hold_confirm_sec,
            open_velocity_rad_s,
            min_open_delta_rad,
            open_position_threshold_rad,
            max_close_duration_sec,
            rewind_sec,
        )
        if not np.isfinite(values).all() or min(values) <= 0.0:
            raise ValueError("motion thresholds must be finite and positive")
        self.direction = direction
        self.direction_sign = self.VALID_DIRECTIONS[direction]
        self.velocity_window_ns = int(velocity_window_sec * 1e9)
        self.start_velocity = float(start_velocity_rad_s)
        self.start_confirm_ns = int(start_confirm_sec * 1e9)
        self.min_close_delta = float(min_close_delta_rad)
        self.settle_velocity = float(settle_velocity_rad_s)
        self.settle_ns = int(settle_sec * 1e9)
        self.hold_tolerance = float(hold_position_tolerance_rad)
        self.hold_confirm_ns = int(hold_confirm_sec * 1e9)
        self.open_velocity = float(open_velocity_rad_s)
        self.min_open_delta = float(min_open_delta_rad)
        self.open_position_threshold = float(open_position_threshold_rad)
        self.max_close_duration_ns = int(max_close_duration_sec * 1e9)
        self.rewind_ns = int(rewind_sec * 1e9)
        self.reset()

    def reset(self):
        self.state = "IDLE"
        self.history = deque()
        self.motion_candidate_stamp = None
        self.motion_candidate_position = None
        self.close_start_stamp = None
        self.close_start_position = None
        self.settle_candidate_stamp = None
        self.settled_stamp = None
        self.settled_position = None
        self.hold_emitted = False
        self.open_candidate_stamp = None
        self.last_stamp = None
        self.open_range_stamp = None

    def _velocity(self):
        if len(self.history) < 2:
            return 0.0
        latest_stamp, latest_position = self.history[-1]
        oldest_stamp, oldest_position = self.history[0]
        elapsed = (latest_stamp - oldest_stamp) / 1e9
        return (latest_position - oldest_position) / elapsed if elapsed > 0.0 else 0.0

    @staticmethod
    def _event(name, sample, **extra):
        return {
            "type": name,
            "stamp_ns": sample.stamp_ns,
            "position_rad": sample.position_rad,
            "velocity_rad_s": sample.velocity_rad_s,
            "closure_velocity_rad_s": sample.closure_velocity_rad_s,
            "closure_delta_rad": sample.closure_delta_rad,
            "state": sample.state,
            **extra,
        }

    def _sample(self, stamp_ns, position_rad, velocity):
        closure_delta = (
            0.0
            if self.close_start_position is None
            else self.direction_sign * (position_rad - self.close_start_position)
        )
        return GripperMotionSample(
            stamp_ns,
            position_rad,
            velocity,
            self.direction_sign * velocity,
            self.state,
            closure_delta,
        )

    def update(self, stamp_ns: int, position_rad: float):
        stamp_ns = int(stamp_ns)
        position_rad = float(position_rad)
        if not np.isfinite(position_rad):
            raise ValueError("joint position must be finite")
        if self.last_stamp is not None and stamp_ns < self.last_stamp - self.rewind_ns:
            self.reset()
        if self.last_stamp is not None and stamp_ns <= self.last_stamp:
            return None, None
        self.last_stamp = stamp_ns
        self.history.append((stamp_ns, position_rad))
        while len(self.history) > 2 and stamp_ns - self.history[0][0] > self.velocity_window_ns:
            self.history.popleft()
        velocity = self._velocity()
        sample = self._sample(stamp_ns, position_rad, velocity)
        event = None

        # Position range takes precedence over velocity while fully open.
        # Small rebounds within that range cannot become a new grasp.
        if self._is_fully_open(position_rad):
            self.motion_candidate_stamp = None
            self.motion_candidate_position = None
            if self.state != 'IDLE':
                if self.open_range_stamp is None:
                    self.open_range_stamp = stamp_ns
                elif stamp_ns-self.open_range_stamp >= self.settle_ns:
                    event = self._event('release_settled', sample, final_position_rad=position_rad)
                    self.state = 'IDLE'
                    self.close_start_stamp = self.close_start_position = None
                    self.settled_stamp = self.settled_position = None
                    self.settle_candidate_stamp = self.open_candidate_stamp = None
            return sample, event
        self.open_range_stamp = None

        if self.state == "IDLE":
            if sample.closure_velocity_rad_s >= self.start_velocity:
                if self.motion_candidate_stamp is None:
                    self.motion_candidate_stamp = stamp_ns
                    # The oldest sample in the velocity window is the last
                    # known open-side position, not the first moved sample.
                    self.motion_candidate_position = self.history[0][1]
                elif stamp_ns - self.motion_candidate_stamp >= self.start_confirm_ns:
                    self.state = "CLOSING"
                    self.close_start_stamp = self.motion_candidate_stamp
                    self.close_start_position = self.motion_candidate_position
                    sample = self._sample(stamp_ns, position_rad, velocity)
                    event = self._event(
                        "close_started",
                        sample,
                        start_stamp_ns=self.close_start_stamp,
                        start_position_rad=self.close_start_position,
                    )
                    self.motion_candidate_stamp = None
            else:
                self.motion_candidate_stamp = None
                self.motion_candidate_position = None

        elif self.state == "CLOSING":
            sample = self._sample(stamp_ns, position_rad, velocity)
            close_duration_ns = stamp_ns - self.close_start_stamp
            if (
                sample.closure_velocity_rad_s <= -self.open_velocity
                and sample.closure_delta_rad < self.min_close_delta
            ):
                self.state = "OPENING"
                self.open_candidate_stamp = stamp_ns
                self.settle_candidate_stamp = None
            elif (
                abs(sample.closure_velocity_rad_s) <= self.settle_velocity
                and sample.closure_delta_rad >= self.min_close_delta
            ):
                if self.settle_candidate_stamp is None:
                    self.settle_candidate_stamp = stamp_ns
                elif stamp_ns - self.settle_candidate_stamp >= self.settle_ns:
                    self.state = "SETTLED"
                    self.settled_stamp = stamp_ns
                    self.settled_position = position_rad
                    self.hold_emitted = False
                    sample = self._sample(stamp_ns, position_rad, velocity)
                    event = self._event(
                        "close_settled",
                        sample,
                        close_duration_sec=(stamp_ns - self.close_start_stamp) / 1e9,
                        final_position_rad=position_rad,
                    )
            else:
                self.settle_candidate_stamp = None

        elif self.state == "SETTLED":
            if sample.closure_velocity_rad_s >= self.start_velocity:
                if self.motion_candidate_stamp is None:
                    self.motion_candidate_stamp = stamp_ns
                    self.motion_candidate_position = position_rad
                elif stamp_ns - self.motion_candidate_stamp >= self.start_confirm_ns:
                    self.state = "CLOSING"
                    self.close_start_stamp = self.motion_candidate_stamp
                    self.close_start_position = self.motion_candidate_position
                    self.settle_candidate_stamp = None
                    sample = self._sample(stamp_ns, position_rad, velocity)
                    event = self._event("close_resumed", sample)
                    self.motion_candidate_stamp = None
            elif sample.closure_velocity_rad_s <= -self.open_velocity:
                self.motion_candidate_stamp = None
                opening_delta = self.direction_sign * (self.settled_position - position_rad)
                if self.open_candidate_stamp is None:
                    self.open_candidate_stamp = stamp_ns
                elif (
                    stamp_ns - self.open_candidate_stamp >= self.start_confirm_ns
                    and opening_delta >= self.min_open_delta
                ):
                    self.state = "OPENING"
                    sample = self._sample(stamp_ns, position_rad, velocity)
                    event = self._event(
                        "release_started",
                        sample,
                        start_stamp_ns=self.open_candidate_stamp,
                        held_duration_sec=(stamp_ns - self.settled_stamp) / 1e9,
                    )
                    self.settle_candidate_stamp = None
            else:
                self.motion_candidate_stamp = None
                self.open_candidate_stamp = None
                stable = abs(position_rad - self.settled_position) <= self.hold_tolerance
                if (
                    stable
                    and not self.hold_emitted
                    and stamp_ns - self.settled_stamp >= self.hold_confirm_ns
                ):
                    self.hold_emitted = True
                    event = self._event(
                        "hold_maintained",
                        sample,
                        held_duration_sec=(stamp_ns - self.settled_stamp) / 1e9,
                        settled_position_rad=self.settled_position,
                    )

        elif self.state == "OPENING":
            if sample.closure_velocity_rad_s >= self.start_velocity:
                self.settle_candidate_stamp = None
                if self.motion_candidate_stamp is None:
                    self.motion_candidate_stamp = stamp_ns
                    self.motion_candidate_position = self.history[0][1]
                elif stamp_ns - self.motion_candidate_stamp >= self.start_confirm_ns:
                    self.state = "CLOSING"
                    self.close_start_stamp = self.motion_candidate_stamp
                    self.close_start_position = self.motion_candidate_position
                    self.open_candidate_stamp = None
                    self.motion_candidate_stamp = None
                    self.motion_candidate_position = None
                    self.hold_emitted = False
                    sample = self._sample(stamp_ns, position_rad, velocity)
                    event = self._event("close_resumed", sample)
            elif abs(sample.closure_velocity_rad_s) <= self.settle_velocity:
                self.motion_candidate_stamp = None
                self.motion_candidate_position = None
                if self.settle_candidate_stamp is None:
                    self.settle_candidate_stamp = stamp_ns
                elif stamp_ns - self.settle_candidate_stamp >= self.settle_ns:
                    fully_open = self._is_fully_open(position_rad)
                    if fully_open:
                        event = self._event(
                            "release_settled", sample, final_position_rad=position_rad
                        )
                        self.state = "IDLE"
                        self.close_start_stamp = None
                        self.close_start_position = None
                        self.settled_stamp = None
                        self.settled_position = None
                        self.settle_candidate_stamp = None
                        self.open_candidate_stamp = None
            else:
                self.settle_candidate_stamp = None
                self.motion_candidate_stamp = None
                self.motion_candidate_position = None

        return sample, event

    def _is_fully_open(self, position_rad: float) -> bool:
        """Return whether the joint reached its calibrated open-side bound."""
        if self.direction == "high":
            return position_rad <= self.open_position_threshold
        return position_rad >= self.open_position_threshold
