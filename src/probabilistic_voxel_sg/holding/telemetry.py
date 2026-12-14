"""Append-only raw holding observations, deliberately separate from decisions."""

from __future__ import annotations

import json
from pathlib import Path


class HoldingTelemetryWriter:
    """Persist one timestamped frame of candidate evidence as JSONL.

    The writer accepts raw measurements only.  It intentionally does not know
    about held thresholds, selected objects, or scene-graph decisions.
    """

    SCHEMA_VERSION = 1

    def __init__(self, output_path: str | Path):
        self.path = Path(output_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("a", encoding="utf-8", buffering=1)

    def write_frame(
        self,
        *,
        frame_index: int,
        stamp_ns: int,
        gate: dict[str, object],
        candidates: list[dict[str, object]],
    ) -> None:
        record = {
            "record_type": "holding_raw_feature_frame",
            "schema_version": self.SCHEMA_VERSION,
            "frame_index": int(frame_index),
            "frame_stamp_ns": int(stamp_ns),
            "gate": dict(gate),
            "candidates": [dict(candidate) for candidate in candidates],
        }
        self._stream.write(json.dumps(record, sort_keys=True) + "\n")

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.close()
