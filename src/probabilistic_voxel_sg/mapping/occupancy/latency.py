"""Clock-safe processing latency metrics for live sensors and bag replay."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ProcessingLatencySample:
    frame_index: int
    sensor_timestamp_s: float
    queue_wait_ms: float
    processing_ms: float
    callback_to_output_ms: float
    timeline_lag_ms: float
    processed_rate_hz: float
    source_clock_comparable: bool
    source_to_output_ms: float | None

    def to_dict(self) -> dict[str, int | float | bool | None]:
        return asdict(self)


class ProcessingLatencyTracker:
    """Compare sensor timeline progress with monotonic processing progress."""

    def __init__(self, *, comparable_clock_limit_s: float = 300.0) -> None:
        if not np.isfinite(comparable_clock_limit_s) or comparable_clock_limit_s <= 0:
            raise ValueError("comparable clock limit must be positive and finite")
        self.comparable_clock_limit_s = float(comparable_clock_limit_s)
        self._first_sensor_timestamp_s: float | None = None
        self._first_completed_monotonic_s: float | None = None
        self._completed_count = 0

    def observe(
        self,
        *,
        frame_index: int,
        sensor_timestamp_s: float,
        arrival_monotonic_s: float,
        processing_start_s: float,
        processing_end_s: float,
        output_wall_time_s: float,
    ) -> ProcessingLatencySample:
        values = np.asarray(
            [
                sensor_timestamp_s,
                arrival_monotonic_s,
                processing_start_s,
                processing_end_s,
                output_wall_time_s,
            ],
            dtype=np.float64,
        )
        if frame_index < 0 or not np.isfinite(values).all():
            raise ValueError("latency inputs must be finite and frame non-negative")
        if not arrival_monotonic_s <= processing_start_s <= processing_end_s:
            raise ValueError("processing timestamps must be monotonic")
        if self._first_sensor_timestamp_s is None:
            self._first_sensor_timestamp_s = float(sensor_timestamp_s)
            self._first_completed_monotonic_s = float(processing_end_s)
        self._completed_count += 1
        wall_elapsed_s = processing_end_s - self._first_completed_monotonic_s
        sensor_elapsed_s = sensor_timestamp_s - self._first_sensor_timestamp_s
        source_clock_age_s = output_wall_time_s - sensor_timestamp_s
        comparable = abs(source_clock_age_s) <= self.comparable_clock_limit_s
        return ProcessingLatencySample(
            frame_index=int(frame_index),
            sensor_timestamp_s=float(sensor_timestamp_s),
            queue_wait_ms=float(
                (processing_start_s - arrival_monotonic_s) * 1000.0
            ),
            processing_ms=float((processing_end_s - processing_start_s) * 1000.0),
            callback_to_output_ms=float(
                (processing_end_s - arrival_monotonic_s) * 1000.0
            ),
            timeline_lag_ms=float((wall_elapsed_s - sensor_elapsed_s) * 1000.0),
            processed_rate_hz=float(
                0.0
                if wall_elapsed_s <= 0.0
                else (self._completed_count - 1) / wall_elapsed_s
            ),
            source_clock_comparable=bool(comparable),
            source_to_output_ms=(
                float(source_clock_age_s * 1000.0) if comparable else None
            ),
        )
