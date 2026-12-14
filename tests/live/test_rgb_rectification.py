from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import importlib.util
from pathlib import Path

# Keep these numerical tests runnable on the host's Python 3.8 too; the ROS
# runtime package itself uses Python 3.9+ typing in its input __init__ imports.
spec = importlib.util.spec_from_file_location('rgb_rectification',
    Path(__file__).resolve().parents[2] /
    'src/probabilistic_voxel_sg/geometry/input/rgb_rectification.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
RGBRectifier = module.RGBRectifier


def calibration():
    k = np.array([[40., 0, 32], [0, 40, 24], [0, 0, 1]])
    p = np.column_stack((k, np.zeros(3)))
    p[0, 0] = 45
    return SimpleNamespace(width=64, height=48, k=k.ravel(),
                           p=p.ravel(), r=np.eye(3).ravel(),
                           d=[-.2, .02, 0., 0., 0.], distortion_model='plumb_bob')


def test_raw_matches_previous_bridge_and_caches_maps():
    info = calibration()
    image = np.random.default_rng(2).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    rectifier = RGBRectifier('raw')
    actual, intrinsics = rectifier.prepare(image, info)
    maps = cv2.initUndistortRectifyMap(info.k.reshape(3, 3), np.array(info.d),
        info.r.reshape(3, 3), info.p.reshape(3, 4)[:, :3], (64, 48), cv2.CV_32FC1)
    assert np.array_equal(actual, cv2.remap(image, *maps, cv2.INTER_LINEAR))
    assert intrinsics.fx == 45
    cached = rectifier._maps
    rectifier.prepare(image, info)
    assert rectifier._maps is cached
    info.d[0] = -.1
    rectifier.prepare(image, info)
    assert rectifier._maps is not cached


def test_rect_is_unchanged_even_when_camera_info_contains_distortion():
    image = np.zeros((48, 64, 3), np.uint8)
    rectifier = RGBRectifier('rect')
    result, intrinsics = rectifier.prepare(image, calibration())
    assert result is image and intrinsics.fx == 45
    assert rectifier._maps is None


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError):
        RGBRectifier('guess')
    with pytest.raises(ValueError):
        RGBRectifier('raw').prepare(np.zeros((24, 32, 3)), calibration())
    info = calibration()
    info.r = np.zeros(9)
    with pytest.raises(ValueError, match='optical TF'):
        RGBRectifier('raw').prepare(np.zeros((48, 64, 3)), info)
