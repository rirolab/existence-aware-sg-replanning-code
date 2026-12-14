"""Immutable persistent-object registry referencing rows in a shared voxel map."""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from .lifecycle import ObjectLifecycleCode


@dataclass(frozen=True)
class ObjectRecord:
    object_id: str
    label: str
    existence_log_odds: float
    lifecycle: ObjectLifecycleCode
    voxel_rows: np.ndarray
    dino_prototype: np.ndarray
    created_frame_index: int
    updated_frame_index: int
    role: str = "movable"

    def __post_init__(self) -> None:
        object_id = str(self.object_id).strip()
        label = str(self.label).strip()
        role = str(self.role).strip()
        voxel_rows = np.array(self.voxel_rows, dtype=np.int64, copy=True)
        prototype = np.array(self.dino_prototype, dtype=np.float32, copy=True)
        if not object_id or not label:
            raise ValueError("object_id and label must be non-empty")
        if role not in {"movable", "stateful_structural", "structural"}:
            raise ValueError("registered object role is invalid")
        if not np.isfinite(self.existence_log_odds):
            raise ValueError("existence_log_odds must be finite")
        if voxel_rows.ndim != 1 or np.any(voxel_rows < 0):
            raise ValueError("voxel_rows must be a non-negative vector")
        if len(np.unique(voxel_rows)) != len(voxel_rows):
            raise ValueError("voxel_rows must not contain duplicates")
        if prototype.ndim != 1 or prototype.size == 0 or not np.isfinite(prototype).all():
            raise ValueError("dino_prototype must be a finite non-empty vector")
        if int(self.created_frame_index) < 0:
            raise ValueError("created_frame_index must be non-negative")
        if int(self.updated_frame_index) < int(self.created_frame_index):
            raise ValueError("updated_frame_index cannot precede creation")
        lifecycle = ObjectLifecycleCode(int(self.lifecycle))
        voxel_rows.setflags(write=False)
        prototype.setflags(write=False)
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "existence_log_odds", float(self.existence_log_odds))
        object.__setattr__(self, "lifecycle", lifecycle)
        object.__setattr__(self, "voxel_rows", voxel_rows)
        object.__setattr__(self, "dino_prototype", prototype)
        object.__setattr__(self, "created_frame_index", int(self.created_frame_index))
        object.__setattr__(self, "updated_frame_index", int(self.updated_frame_index))
        object.__setattr__(self, "role", role)


@dataclass(frozen=True)
class ObjectRegistry:
    records: tuple[ObjectRecord, ...]

    def __post_init__(self) -> None:
        records = tuple(self.records)
        object_ids = [record.object_id for record in records]
        if len(set(object_ids)) != len(object_ids):
            raise ValueError("object IDs must be unique")
        structural_labels = [
            record.label for record in records if record.role != "movable"
        ]
        if len(set(structural_labels)) != len(structural_labels):
            raise ValueError("structural labels must be unique")
        feature_dims = {record.dino_prototype.size for record in records}
        if len(feature_dims) > 1:
            raise ValueError("all DINO prototypes must use the same feature dimension")
        object.__setattr__(self, "records", records)

    def get(self, object_id: str) -> ObjectRecord:
        for record in self.records:
            if record.object_id == object_id:
                return record
        raise KeyError(object_id)

    def allocate_object_id(self, label: str) -> str:
        """Return the next unused human-readable ID for one movable class."""

        key = str(label).strip().lower()
        if not key:
            raise ValueError("object label must be non-empty")
        slug = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
        if not slug:
            raise ValueError("object label must contain an ASCII letter or digit")
        existing = {record.object_id for record in self.records}
        sequence = 1
        while f"{slug}_{sequence:04d}" in existing:
            sequence += 1
        return f"{slug}_{sequence:04d}"

    @property
    def feature_dimension(self) -> int:
        return 0 if not self.records else int(self.records[0].dino_prototype.size)

    def validate_voxel_rows(self, voxel_count: int) -> None:
        if voxel_count < 0:
            raise ValueError("voxel_count must be non-negative")
        for record in self.records:
            if np.any(record.voxel_rows >= voxel_count):
                raise ValueError(f"{record.object_id} references a missing voxel row")
