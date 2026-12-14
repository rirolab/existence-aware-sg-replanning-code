from pathlib import Path

import yaml


def test_live_oak_config_matches_stable_recording_profile() -> None:
    package_root = Path(__file__).resolve().parents[2]
    config_path = package_root / "configs" / "input" / "oak_rgbd_refined.yaml"
    parameters = yaml.safe_load(config_path.read_text())["/oak"]["ros__parameters"]

    assert parameters["camera"]["i_nn_type"] == "none"
    assert parameters["camera"]["i_enable_ir"] is True
    assert parameters["camera"]["i_laser_dot_brightness"] == 200
    assert parameters["rgb"]["i_fps"] == 30.0
    assert parameters["stereo"]["i_subpixel"] is True
    assert parameters["stereo"]["i_lr_check"] is True
    assert "i_enable_speckle_filter" not in parameters["stereo"]
