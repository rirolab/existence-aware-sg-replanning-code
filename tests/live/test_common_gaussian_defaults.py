"""The live CLI uses the depth-only common Gaussian model and rejects removed options."""

import pytest

from probabilistic_voxel_sg.runtime.node import build_parser

BASE_ARGS = ["--scene-config", "scene.json", "--registration-config", "registration.yaml"]


def test_live_defaults_use_fixed_depth_gaussian_without_object_fitting():
    args = build_parser().parse_args(BASE_ARGS)
    assert args.object_existence_config.name == "object_existence.json"
    assert args.object_reference_config.name == "object_reference.json"
    assert not hasattr(args, "object_appearance_mode")
    assert not hasattr(args, "object_rgbd_model")


@pytest.mark.parametrize("option,value", [
    ("--object-rgbd-model", "dino-gaussian-common"),
    ("--absence-model", "object-depth"),
    ("--object-appearance-mode", "apply"),
    ("--startup-object-calibration", "apply"),
])
def test_live_cli_rejects_removed_options(option, value):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(BASE_ARGS + [option, value])
    assert error.value.code == 2
