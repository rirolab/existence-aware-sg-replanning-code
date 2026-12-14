"""Tracker output contracts that do not imply persistent object identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Track2D:
    """One current-frame detection associated with a short-term track ID."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    label: str
    detection_score: float
    tracking_score: float
    source_detection_index: int
    state: str = "observed"

    def __post_init__(self) -> None:
        box = tuple(float(value) for value in self.bbox_xyxy)
        if self.track_id < 0:
            raise ValueError("track_id must be non-negative")
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("bbox_xyxy must contain four finite values")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("bbox_xyxy must have positive width and height")
        if not str(self.label).strip():
            raise ValueError("track label must be non-empty")
        for name, score in (
            ("detection_score", self.detection_score),
            ("tracking_score", self.tracking_score),
        ):
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.source_detection_index < 0:
            raise ValueError("source_detection_index must be non-negative")
        if self.state != "observed":
            raise ValueError("only detector-observed tracks are currently supported")
        object.__setattr__(self, "bbox_xyxy", box)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "label": self.label,
            "detection_score": float(self.detection_score),
            "tracking_score": float(self.tracking_score),
            "source_detection_index": self.source_detection_index,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Track2D":
        return cls(
            track_id=int(value["track_id"]),
            bbox_xyxy=tuple(value["bbox_xyxy"]),
            label=str(value["label"]),
            detection_score=float(value["detection_score"]),
            tracking_score=float(value["tracking_score"]),
            source_detection_index=int(value["source_detection_index"]),
            state=str(value.get("state", "observed")),
        )


@dataclass(frozen=True)
class TrackingFrame:
    """All observed tracks emitted for one ordered video frame."""

    frame_index: int
    timestamp_s: float
    image_size: tuple[int, int]
    tracks: tuple[Track2D, ...]

    def __post_init__(self) -> None:
        width, height = (int(value) for value in self.image_size)
        tracks = tuple(self.tracks)
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if not np.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        if width <= 0 or height <= 0:
            raise ValueError("image_size must be positive")
        if len({track.source_detection_index for track in tracks}) != len(tracks):
            raise ValueError("source detection may be associated with at most one track")
        object.__setattr__(self, "image_size", (width, height))
        object.__setattr__(self, "tracks", tracks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "frame_index": self.frame_index,
            "timestamp_s": float(self.timestamp_s),
            "image_size": list(self.image_size),
            "tracks": [track.to_dict() for track in self.tracks],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TrackingFrame":
        if value.get("schema_version") != 1:
            raise ValueError("unsupported tracking-frame schema version")
        return cls(
            frame_index=int(value["frame_index"]),
            timestamp_s=float(value["timestamp_s"]),
            image_size=tuple(value["image_size"]),
            tracks=tuple(Track2D.from_dict(item) for item in value["tracks"]),
        )
