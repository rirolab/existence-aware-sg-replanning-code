from pathlib import Path

import json
import pytest

from probabilistic_voxel_sg.mapping.registry import load_scene_object_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("capabilities", [None, [], {"missing": ["on"]}, {"pot": ["above"]}, {"pot": "on"}, {"pot": []}])
def test_scene_rejects_invalid_relation_capabilities(tmp_path, capabilities):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"schema_version": 2, "scene_id": "test",
        "movable_classes": [{"label": "pot"}], "receptacle_capabilities": capabilities}))
    with pytest.raises(ValueError):
        load_scene_object_config(path)


def test_scene_distinguishes_legacy_and_explicit_empty_capabilities(tmp_path):
    path = tmp_path / "scene.json"
    payload = {"schema_version": 2, "scene_id": "test", "movable_classes": [{"label": "pot"}]}
    path.write_text(json.dumps(payload))
    assert load_scene_object_config(path).receptacle_capabilities is None
    payload["receptacle_capabilities"] = {}
    path.write_text(json.dumps(payload))
    assert load_scene_object_config(path).receptacle_capabilities == ()
    payload["receptacle_capabilities"] = {"pot": ["in"]}
    path.write_text(json.dumps(payload))
    assert dict(load_scene_object_config(path).receptacle_capabilities) == {"pot": ("in",)}


def test_refrigerator_has_configured_countertop_overhang() -> None:
    config = load_scene_object_config(PROJECT_ROOT / "configs/scenes/eval2_t08.json")

    refrigerator = config.class_config("compact refrigerator")
    assert refrigerator.countertop_xy_overhang_m == 0.15
    assert all(
        item.countertop_xy_overhang_m == 0.0
        for item in config.structures
        if item.label != "compact refrigerator"
    )


def test_movable_class_can_override_its_submap_voxel_size(tmp_path) -> None:
    path = tmp_path / "objects.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scene_id": "sizes",
                "movable_classes": [
                    {"label": "pot", "submap_voxel_size_m": 0.02},
                    {"label": "cup"},
                ],
            }
        ),
        encoding="utf-8",
    )

    config = load_scene_object_config(path)

    assert config.class_config("pot").submap_voxel_size_m == 0.02
    assert config.class_config("cup").submap_voxel_size_m is None


def test_config_rejects_nonpositive_submap_voxel_size(tmp_path) -> None:
    path = tmp_path / "objects.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scene_id": "bad-size",
                "movable_classes": [{"label": "pot", "submap_voxel_size_m": 0}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="submap voxel size"):
        load_scene_object_config(path)


def test_scene_default_applies_when_movable_has_no_override(tmp_path) -> None:
    path = tmp_path / "objects.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scene_id": "sizes",
                "default_submap_voxel_size_m": 0.02,
                "movable_classes": [{"label": "cup"}],
            }
        ),
        encoding="utf-8",
    )

    config = load_scene_object_config(path)

    assert config.default_submap_voxel_size_m == 0.02
