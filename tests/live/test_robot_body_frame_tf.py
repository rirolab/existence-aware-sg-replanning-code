"""Body and gripper share current-frame TF, never stale frame transforms."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from probabilistic_voxel_sg.geometry.robot_body import RobotBodyOcclusion, RobotBodyOcclusionConfig
from probabilistic_voxel_sg.core import CameraIntrinsics
from probabilistic_voxel_sg.geometry.input import resolve_transform_chain


def runtime(enabled=True, gripper=True):
    path = Path(__file__).resolve().parents[2] / 'src/probabilistic_voxel_sg/runtime/node.py'
    tree = ast.parse(path.read_text())
    names = {'_robot_body_masks', '_robot_body_camera_from_link', '_transforms_at_stamp'}
    methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(methods) == 3
    config = RobotBodyOcclusionConfig(enabled=enabled, mesh_cache=None,
        link_prefixes=('arm', 'gripper'), splat_radius_px=1, depth_tolerance_m=.04,
        missing_support_radius_px=1, close_radius_px=1, effective_margin_m=.005,
        max_tf_age_ms=100., mask_overlap_hold_ratio=.03)
    resolver = Mock(wraps=resolve_transform_chain)
    namespace = dict(np=np, robot_body_config=config,
        args=SimpleNamespace(camera_frame='camera'), resolve_transform_chain=resolver)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
    cls = type('RuntimeMethods', (), {m.name: namespace[m.name] for m in methods})
    node = cls()
    provider = RobotBodyOcclusion.__new__(RobotBodyOcclusion)
    provider.config = config
    provider._points_by_link = {'arm_r_link': np.array([[0., 0., 1.]])}
    if gripper:
        provider._points_by_link['gripper_r_tip'] = np.array([[.2, 0., 1.]])
    provider.mask = Mock(wraps=provider.mask)
    provider.raw_mask_for_links = Mock(wraps=provider.raw_mask_for_links)
    node._robot_body_occlusion = provider
    node._static_transforms = {}
    node._transform_history = {('camera', name): [(100_000_000, np.eye(4))]
                               for name in provider.link_names}
    node._transforms_at_stamp = Mock(wraps=node._transforms_at_stamp)
    return node, resolver


INTRINSICS = CameraIntrinsics(10., 10., 4., 4., 9, 9)


@pytest.mark.parametrize('invalid_depth', [False, True])
def test_one_tf_resolution_per_link_and_identical_masks(invalid_depth):
    node, resolver = runtime()
    provider = node._robot_body_occlusion
    depth = np.ones((9, 9), np.float32)
    if invalid_depth:
        depth[4, 5] = np.nan
    body, gripper = node._robot_body_masks(depth, INTRINSICS, 100_000_000)
    node._transforms_at_stamp.assert_called_once_with(100_000_000)
    assert resolver.call_count == len(provider.link_names)
    shared = provider.mask.call_args.args[2]
    assert provider.raw_mask_for_links.call_args.args[2] is shared
    expected_body = provider.mask(depth, INTRINSICS, dict(shared))
    expected_gripper = provider.raw_mask_for_links(depth, INTRINSICS, dict(shared), ('gripper_r_tip',))
    np.testing.assert_array_equal(body.raw_mask, expected_body.raw_mask)
    np.testing.assert_array_equal(body.effective_mask, expected_body.effective_mask)
    np.testing.assert_array_equal(gripper, expected_gripper)
    assert np.any(gripper)


def test_next_frame_refreshes_then_expired_tf_produces_no_masks():
    node, _ = runtime()
    depth = np.ones((9, 9), np.float32)
    _, first = node._robot_body_masks(depth, INTRINSICS, 100_000_000)
    moved = np.eye(4)
    moved[0, 3] = -.4
    node._transform_history[('camera', 'gripper_r_tip')].append((150_000_000, moved))
    _, second = node._robot_body_masks(depth, INTRINSICS, 150_000_000)
    assert not np.array_equal(first, second)
    body, third = node._robot_body_masks(depth, INTRINSICS, 300_000_001)
    assert body is None and not np.any(third)
    assert node._transforms_at_stamp.call_count == 3
    assert node._robot_body_occlusion.mask.call_count == 2


def test_future_or_missing_link_tf_does_not_reuse_previous_result():
    node, _ = runtime()
    depth = np.ones((9, 9), np.float32)
    body, gripper = node._robot_body_masks(depth, INTRINSICS, 99_000_000)
    assert body is None and not np.any(gripper)
    node._transform_history.pop(('camera', 'arm_r_link'))
    body, gripper = node._robot_body_masks(depth, INTRINSICS, 100_000_000)
    assert body is None and not np.any(gripper)
    node._robot_body_occlusion.mask.assert_not_called()


def test_disabled_skips_tf_and_no_gripper_keeps_body_only():
    node, resolver = runtime(enabled=False)
    depth = np.ones((9, 9), np.float32)
    body, gripper = node._robot_body_masks(depth, INTRINSICS, 100_000_000)
    assert body is None and not np.any(gripper)
    resolver.assert_not_called()
    node._transforms_at_stamp.assert_not_called()
    node, _ = runtime(gripper=False)
    body, gripper = node._robot_body_masks(depth, INTRINSICS, 100_000_000)
    assert np.any(body.raw_mask) and not np.any(gripper)
    # The whole-body mask itself calls raw_mask_for_links once.
    assert node._robot_body_occlusion.raw_mask_for_links.call_count == 1
