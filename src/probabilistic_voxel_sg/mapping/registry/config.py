"""Scene structures and movable class catalogue without singleton object priors."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


VALID_OBJECT_ROLES = frozenset(
    {"excluded", "movable", "stateful_structural", "structural"}
)
STRUCTURAL_ROLES = frozenset({"stateful_structural", "structural"})
RECEPTACLE_ROLES = frozenset(
    {"none", "support", "container", "articulated_container"}
)


@dataclass(frozen=True)
class ConfiguredObject:
    """One structural identity or one movable/excluded detection class."""

    object_id: str | None
    label: str
    role: str
    receptacle_role: str = "none"
    countertop_xy_overhang_m: float = 0.0
    submap_voxel_size_m: float | None = None

    def __post_init__(self) -> None:
        object_id = None if self.object_id is None else str(self.object_id).strip()
        label = str(self.label).strip()
        role = str(self.role).strip()
        receptacle_role = str(self.receptacle_role).strip()
        countertop_xy_overhang_m = float(self.countertop_xy_overhang_m)
        submap_voxel_size_m = (
            None
            if self.submap_voxel_size_m is None
            else float(self.submap_voxel_size_m)
        )
        if self.object_id is not None and not object_id:
            raise ValueError("configured object ID must be non-empty when provided")
        if not label:
            raise ValueError("configured label must be non-empty")
        if role not in VALID_OBJECT_ROLES:
            raise ValueError(f"unsupported object role: {role}")
        if receptacle_role not in RECEPTACLE_ROLES:
            raise ValueError(f"unsupported receptacle role: {receptacle_role}")
        if role in STRUCTURAL_ROLES and object_id is None:
            raise ValueError("structural objects require a fixed object ID")
        if (
            not math.isfinite(countertop_xy_overhang_m)
            or countertop_xy_overhang_m < 0.0
        ):
            raise ValueError("countertop XY overhang must be finite and non-negative")
        if role not in STRUCTURAL_ROLES and countertop_xy_overhang_m != 0.0:
            raise ValueError("countertop XY overhang is only valid for structures")
        if submap_voxel_size_m is not None and (
            not math.isfinite(submap_voxel_size_m) or submap_voxel_size_m <= 0.0
        ):
            raise ValueError("submap voxel size must be finite and positive")
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "receptacle_role", receptacle_role)
        object.__setattr__(
            self, "countertop_xy_overhang_m", countertop_xy_overhang_m
        )
        object.__setattr__(self, "submap_voxel_size_m", submap_voxel_size_m)


@dataclass(frozen=True)
class SceneObjectConfig:
    scene_id: str
    objects: tuple[ConfiguredObject, ...]
    default_submap_voxel_size_m: float | None = None
    # None: legacy geometry-only inference. Empty tuple: no allowed parents.
    receptacle_capabilities: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    detector_only_classes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        scene_id = str(self.scene_id).strip()
        objects = tuple(self.objects)
        suppression = self.detector_only_classes
        if not isinstance(suppression, (list, tuple)) or any(
            not isinstance(label, str) or not label.strip()
            or label != label.strip().lower() for label in suppression
        ):
            raise ValueError("detector_only_classes must contain non-empty lowercase labels")
        if set(suppression) & {item.label for item in objects if item.role == "movable"}:
            raise ValueError("detector-only classes cannot also be movable classes")
        object.__setattr__(self, "detector_only_classes", tuple(dict.fromkeys(suppression)))
        default_submap_voxel_size_m = (
            None
            if self.default_submap_voxel_size_m is None
            else float(self.default_submap_voxel_size_m)
        )
        if not scene_id:
            raise ValueError("scene_id must be non-empty")
        object_ids = [item.object_id for item in objects if item.object_id is not None]
        labels = [item.label for item in objects]
        if len(set(object_ids)) != len(object_ids):
            raise ValueError("configured structural object IDs must be unique")
        if len(set(labels)) != len(labels):
            raise ValueError("configured class labels must be unique")
        if self.receptacle_capabilities is not None:
            capabilities = tuple((label, tuple(relations))
                                 for label, relations in self.receptacle_capabilities)
            permitted_labels = {item.label for item in objects if item.role != "excluded"}
            if len({label for label, _ in capabilities}) != len(capabilities):
                raise ValueError("duplicate receptacle capability labels")
            for label, relations in capabilities:
                if label not in permitted_labels:
                    raise ValueError(f"unknown receptacle capability label: {label}")
                if not relations or set(relations) - {"on", "in"}:
                    raise ValueError("receptacle capabilities must contain on/in relations")
            object.__setattr__(self, "receptacle_capabilities", capabilities)
        if default_submap_voxel_size_m is not None and (
            not math.isfinite(default_submap_voxel_size_m)
            or default_submap_voxel_size_m <= 0.0
        ):
            raise ValueError("default submap voxel size must be finite and positive")
        object.__setattr__(self, "scene_id", scene_id)
        object.__setattr__(self, "objects", objects)
        object.__setattr__(
            self, "default_submap_voxel_size_m", default_submap_voxel_size_m
        )

    @property
    def structures(self) -> tuple[ConfiguredObject, ...]:
        return tuple(item for item in self.objects if item.role in STRUCTURAL_ROLES)

    @property
    def movable_classes(self) -> tuple[ConfiguredObject, ...]:
        return tuple(item for item in self.objects if item.role == "movable")

    @property
    def detection_labels(self) -> tuple[str, ...]:
        """All configured labels, retained for backwards-compatible callers."""

        return tuple(item.label for item in self.objects)

    @property
    def calibration_detection_labels(self) -> tuple[str, ...]:
        """Structures plus movable masks used only to clean startup heights."""

        return tuple(dict.fromkeys(
            item.label for item in (*self.structures, *self.movable_classes)
        ))

    @property
    def runtime_detection_labels(self) -> tuple[str, ...]:
        """Movables plus detector-only distractors after workspace calibration."""

        return tuple(dict.fromkeys(
            [item.label for item in self.movable_classes] + list(self.detector_only_classes)
        ))

    def class_config(self, label: str) -> ConfiguredObject:
        key = str(label).strip()
        for item in self.objects:
            if item.label == key:
                return item
        raise KeyError(key)

    def role_for(self, object_id: str, label: str) -> str:
        """Resolve a fixed structure by ID or a runtime movable by class."""

        key = str(object_id).strip()
        for item in self.structures:
            if item.object_id == key:
                if item.label != str(label).strip():
                    raise ValueError("structural object ID and label do not match")
                return item.role
        item = self.class_config(label)
        if item.role in STRUCTURAL_ROLES:
            raise ValueError("unknown structural object ID")
        return item.role


def load_scene_object_config(path: str | Path) -> SceneObjectConfig:
    source = Path(path).expanduser()
    with source.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    version = int(payload.get("schema_version", -1))
    if version == 1:
        objects = tuple(
            ConfiguredObject(
                object_id=(
                    item["object_id"]
                    if item["role"] in STRUCTURAL_ROLES
                    else None
                ),
                label=item["label"],
                role=item["role"],
                receptacle_role=item.get("receptacle_role", "none"),
                countertop_xy_overhang_m=item.get(
                    "countertop_xy_overhang_m", 0.0
                ),
                submap_voxel_size_m=item.get("submap_voxel_size_m"),
            )
            for item in payload["objects"]
        )
    elif version == 2:
        structures = tuple(
            ConfiguredObject(
                object_id=item["object_id"],
                label=item["label"],
                role=item["role"],
                receptacle_role=item.get("receptacle_role", "none"),
                countertop_xy_overhang_m=item.get("countertop_xy_overhang_m", 0.0),
                submap_voxel_size_m=item.get("submap_voxel_size_m"),
            )
            for item in payload.get("structures", ())
        )
        movable = tuple(
            ConfiguredObject(
                object_id=None,
                label=item["label"],
                role="movable",
                receptacle_role=item.get("receptacle_role", "none"),
                submap_voxel_size_m=item.get("submap_voxel_size_m"),
            )
            for item in payload.get("movable_classes", ())
        )
        excluded = tuple(
            ConfiguredObject(None, item["label"], "excluded")
            for item in payload.get("excluded_classes", ())
        )
        objects = structures + movable + excluded
    else:
        raise ValueError("unsupported scene-object config schema version")
    capabilities = payload.get("receptacle_capabilities")
    if "receptacle_capabilities" in payload:
        if not isinstance(capabilities, dict) or any(
            not isinstance(relations, list) for relations in capabilities.values()
        ):
            raise ValueError("receptacle_capabilities must map labels to relation lists")
        capabilities = tuple((label, tuple(relations))
                             for label, relations in capabilities.items())
    return SceneObjectConfig(
        scene_id=payload["scene_id"],
        objects=objects,
        default_submap_voxel_size_m=payload.get("default_submap_voxel_size_m"),
        receptacle_capabilities=capabilities,
        detector_only_classes=payload.get("detector_only_classes", ()),
    )
