"""Unchanged masks reuse only this frame's successfully lifted geometry."""
import ast
from dataclasses import dataclass, replace
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, Detection2D, InstanceMask, RGBDFrame
from probabilistic_voxel_sg.geometry.lifting import InsufficientDepthError, lift_instance_to_world
from probabilistic_voxel_sg.mapping.ownership import exclude_receptacle_foreground_masks


@dataclass(frozen=True)
class Observation:
    label: str
    mask: np.ndarray
    box_xyxy: tuple = (0., 0., 32., 24.)
    detector_score: float = .9


def methods(margin):
    # The ROS node class is local to main(). Exercise its actual methods
    # without starting ROS, model servers, or a camera.
    path = Path(__file__).resolve().parents[2] / 'src/probabilistic_voxel_sg/runtime/node.py'
    tree = ast.parse(path.read_text())
    names = {'_replace_lifted_mask', '_exclude_receptacle_foreground_masks'}
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(functions) == 2
    namespace = dict(np=np, replace=replace, Any=Any, RGBDFrame=RGBDFrame,
        InstanceMask=InstanceMask, Detection2D=Detection2D,
        InsufficientDepthError=InsufficientDepthError, lift_instance_to_world=lift_instance_to_world,
        exclude_receptacle_foreground_masks=exclude_receptacle_foreground_masks,
        receptacle_role_by_label={'pot': 'container', 'carrot': 'none'},
        args=SimpleNamespace(receptacle_foreground_margin_px=margin))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    node = SimpleNamespace(filter_calls=[], relift_calls=[])

    def workspace_filter(cloud, track_id):
        node.filter_calls.append(track_id)
        # Preserve a deterministic filtered subset, as the production filter does.
        keep = cloud.points_world[:, 0] >= -.1
        if not np.any(keep):
            return None
        return replace(cloud, points_world=cloud.points_world[keep],
            colors_rgb=cloud.colors_rgb[keep], pixels_uv=cloud.pixels_uv[keep])

    node._filter_workspace_cloud = workspace_filter
    original = MethodType(namespace['_replace_lifted_mask'], node)

    def relift(track_id, record, mask, frame):
        node.relift_calls.append(track_id)
        return original(track_id, record, mask, frame)

    node._replace_lifted_mask = relift
    node.exclude = MethodType(namespace['_exclude_receptacle_foreground_masks'], node)
    return node


def scene(depth=1.):
    shape = (24, 32)
    frame = RGBDFrame(rgb=np.arange(24*32*3, dtype=np.uint8).reshape(24, 32, 3),
        depth_m=np.full(shape, depth, np.float32),
        intrinsics=CameraIntrinsics(80., 80., 16., 12., 32, 24),
        pose=CameraPose.identity(), timestamp_s=0., frame_id='camera')
    pot = np.zeros(shape, bool)
    pot[3:21, 4:28] = True
    return frame, pot


def lift_records(node, frame, masks):
    records = {}
    for track, (label, mask) in enumerate(zip(('pot', 'carrot'), masks)):
        seed = (Observation(label, mask), None, None, 0., None)
        records[track] = node._replace_lifted_mask(track, seed, mask, frame)
    node.relift_calls.clear()
    node.filter_calls.clear()
    return records


def assert_record_equal(actual, expected):
    assert actual[0].label == expected[0].label
    np.testing.assert_array_equal(actual[0].mask, expected[0].mask)
    np.testing.assert_array_equal(actual[2], expected[2])
    assert actual[3:] == expected[3:]
    if expected[1] is None:
        assert actual[1] is None
    else:
        for attr in ('points_world', 'pixels_uv', 'colors_rgb'):
            np.testing.assert_array_equal(getattr(actual[1], attr), getattr(expected[1], attr))


@pytest.mark.parametrize('margin', [0, 3])
@pytest.mark.parametrize('overlap', [False, True])
def test_pot_relifts_only_if_changed_and_carrot_reuses_exact_cloud(margin, overlap):
    node = methods(margin)
    frame, pot = scene()
    carrot = np.zeros_like(pot)
    carrot[12, 16] = overlap
    if not overlap:
        carrot[0, 31] = True
    masks = (pot, carrot)
    records = lift_records(node, frame, masks)
    before = [mask.copy() for mask in masks]
    result = node.exclude({0: 'pot_1', 1: 'carrot_1'}, records, frame)
    assert result[1] is records[1]
    assert node.relift_calls == ([0] if overlap else [])
    assert node.filter_calls == ([0] if overlap else [])
    if not overlap:
        assert result[0] is records[0]
    # Compare every output field with the original always-re-lift path.
    filtered = exclude_receptacle_foreground_masks(
        {'0': pot, '1': carrot}, {'0': 'container', '1': 'none'}, foreground_margin_px=margin)
    for track in (0, 1):
        expected = node._replace_lifted_mask(track, records[track], filtered.masks_by_key[str(track)], frame)
        assert_record_equal(result[track], expected)
        np.testing.assert_array_equal(masks[track], before[track])
        audit = node._mask_audit_by_object_id[('pot_1', 'carrot_1')[track]]
        assert audit['final_geometry_mask_pixels'] == np.count_nonzero(filtered.masks_by_key[str(track)])
        assert track in node._receptacle_overlay_masks


def test_same_mask_in_next_frame_uses_new_depth_not_previous_cloud():
    node = methods(0)
    outputs = []
    for depth in (1., 1.5):
        frame, pot = scene(depth)
        carrot = np.zeros_like(pot)
        carrot[0, 31] = True
        records = lift_records(node, frame, (pot, carrot))
        result = node.exclude({0: 'pot_1', 1: 'carrot_1'}, records, frame)
        assert result[0] is records[0]
        np.testing.assert_allclose(result[0][1].points_world[:, 2], depth)
        outputs.append(result[0][1])
    assert outputs[0] is not outputs[1]


@pytest.mark.parametrize('depth', [float('nan'), 1.])
def test_unavailable_cloud_keeps_original_relift_path(depth):
    node = methods(0)
    frame, pot = scene(depth)
    record = (Observation('pot', pot), None, np.zeros_like(pot), 0., None)
    result = node.exclude({0: 'pot_1'}, {0: record}, frame)
    assert node.relift_calls == [0]
    expected = node._replace_lifted_mask(0, record, pot, frame)
    assert_record_equal(result[0], expected)
