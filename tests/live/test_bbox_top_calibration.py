"""Exclusion-only startup masks lower bbox top without trimming stored shape."""
from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path
import ast
import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.geometry.bbox_height import (
    BBoxTopCalibrator, lower_bbox_top, movable_exclusion_mask,
)
from probabilistic_voxel_sg.geometry.workspace import WorkspaceCalibrator, WorkspaceCalibrationConfig
from probabilistic_voxel_sg.mapping.registry import load_scene_object_config
from probabilistic_voxel_sg.mapping.ownership import exclude_receptacle_foreground_masks
from probabilistic_voxel_sg.scene_graph import WorldAABB, SpatialRelationConfig
from probabilistic_voxel_sg.runtime.node import build_parser, build_spatial_relation_status

ROOT = Path(__file__).resolve().parents[2]


def test_startup_vocabulary_includes_movables_but_not_suppression_and_runtime_excludes_structures():
    scene = load_scene_object_config(ROOT / 'configs/scenes/eval2_t08.json')
    assert set(scene.calibration_detection_labels) == {o.label for o in scene.objects}
    assert set(o.label for o in scene.structures).isdisjoint(
        set(scene.runtime_detection_labels) - set(scene.detector_only_classes))


def test_exclusion_selects_only_confident_movables_and_preserves_masks():
    masks=[np.eye(10,dtype=bool),np.ones((10,10),bool)]
    observations=[SimpleNamespace(label=label,mask=mask,detector_score=score)
        for label,mask,score in [('pot',masks[0],.8),('onion',masks[1],.2),('shelf',masks[1],.9)]]
    result=movable_exclusion_mask(observations,{'pot','onion'},(10,10),.4)
    np.testing.assert_array_equal(result,masks[0])
    result[:]=False
    assert masks[0].sum()==10


@pytest.mark.parametrize('margin', [0, 1, 3, 5])
@pytest.mark.parametrize('location', [None, (0, 0), (7, 7)])
def test_startup_and_container_use_identical_margin(margin, location):
    content = np.zeros((15, 15), dtype=bool)
    if location is not None:
        content[location] = True
    original = content.copy()
    support = np.ones_like(content)
    observations = [SimpleNamespace(label='pot', mask=content, detector_score=.8),
                    SimpleNamespace(label='onion', mask=support, detector_score=.2),
                    SimpleNamespace(label='shelf', mask=support, detector_score=.9)]
    startup = movable_exclusion_mask(observations, {'pot', 'onion'}, content.shape, .4,
                                     foreground_margin_px=margin)
    runtime = exclude_receptacle_foreground_masks(
        {'support': support, 'pot': content}, {'support': 'support'},
        foreground_margin_px=margin)
    np.testing.assert_array_equal(startup, runtime.dilated_foreground_masks_by_key['support'])
    np.testing.assert_array_equal(~startup, runtime.masks_by_key['support'])
    np.testing.assert_array_equal(content, original)
    if location == (7, 7):
        assert startup.sum() == (2 * margin + 1) ** 2
    elif location == (0, 0):
        assert startup.sum() == (margin + 1) ** 2
    else:
        assert not startup.any()


def test_startup_rejects_negative_margin():
    with pytest.raises(ValueError, match='non-negative'):
        movable_exclusion_mask([], set(), (10, 10), .4, foreground_margin_px=-1)


def test_runtime_wires_same_cli_margin_to_both_exclusion_paths():
    assert build_parser().get_default('receptacle_foreground_margin_px') == 3
    tree = ast.parse((ROOT/'src/probabilistic_voxel_sg/runtime/node.py').read_text())
    for name in ('movable_exclusion_mask', 'exclude_receptacle_foreground_masks'):
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == name]
        assert len(calls) == 1
        margin = next(k.value for k in calls[0].keywords if k.arg == 'foreground_margin_px')
        assert ast.unparse(margin) == 'args.receptacle_foreground_margin_px'


def test_top_requires_points_fraction_and_stability_then_never_shrinks_again():
    top=BBoxTopCalibrator()
    top.observe(np.ones(49),49)
    assert not top.ready and top.reason=='insufficient_clean_points'
    top.observe(np.ones(50),1000)
    assert not top.ready
    for z in [.9,1.1,.9]: top.observe(np.full(100,z),100)
    assert not top.ready and top.reason=='unstable_height'
    for z in [.9,.905,.9]: top.observe(np.full(100,z),100)
    assert top.ready and top.upper_m==pytest.approx(.9)
    top.observe(np.zeros(100),100)
    assert top.upper_m==pytest.approx(.9)


def test_only_z_max_changes_and_on_stove_becomes_valid():
    stove=WorldAABB('stove','stove',np.array([.42,-.08,.81]),np.array([.78,.31,1.07]),1406)
    pot=WorldAABB('pot','pot',np.array([.44,-.06,.90]),np.array([.7,.2,1.08]),413)
    table=WorldAABB('table','countertop',np.array([.41,-.64,.78]),np.array([.93,.99,.85]),4587)
    fixed=lower_bbox_top(stove,.9)
    np.testing.assert_array_equal(fixed.min_xyz,stove.min_xyz)
    np.testing.assert_array_equal(fixed.max_xyz[:2],stove.max_xyz[:2])
    assert stove.max_xyz[2]==1.07 and fixed.source_voxel_count==1406
    config=SpatialRelationConfig(min_relation_confidence=.5,countertop_fallback_only=True)
    edges,_=build_spatial_relation_status([pot,fixed,table],config)
    assert any(e['child']=='pot' and e['parent']=='stove' and e['relation']=='on' for e in edges)
    for upper in [None,np.nan,.7,1.2]: assert lower_bbox_top(stove,upper) is stove


def frame_and_masks(fully_hidden=False):
    depth=np.ones((40,40),np.float32)
    stove=np.zeros(depth.shape,bool);stove[10:30,10:30]=True
    pot=np.zeros(depth.shape,bool);pot[15:25,15:25]=True
    depth[stove]=.9;depth[pot]=.7
    pose=np.diag([1.,-1.,-1.,1.]);pose[2,3]=1.
    frame=RGBDFrame(rgb=np.zeros((*depth.shape,3),np.uint8),depth_m=depth,
        intrinsics=CameraIntrinsics(100.,100.,19.5,19.5,40,40),
        pose=CameraPose(pose),timestamp_s=0.,frame_id='camera')
    return frame,{'countertop':~stove,'stove':stove},stove.copy() if fully_hidden else pot


def calibrator():
    return WorkspaceCalibrator(WorkspaceCalibrationConfig(warmup_frames=3,min_countertop_points=20),
        structural_labels=('countertop','stove'),sink_enabled=False)


def test_margin_removes_high_mask_boundary_from_startup_height_only():
    frame, masks, pot = frame_and_masks()
    # Simulate a three-pixel pot/depth fringe outside the segmentation mask.
    depth = frame.depth_m.copy()
    depth[12:28, 12:28] = .7
    frame = replace(frame, depth_m=depth)
    raw_depth = frame.depth_m.copy()
    estimates = []
    for margin in (0, 3):
        exclusion = movable_exclusion_mask(
            [SimpleNamespace(label='pot', mask=pot, detector_score=.8)],
            {'pot'}, pot.shape, .4, foreground_margin_px=margin)
        cal = calibrator()
        for _ in range(3):
            cal.update(frame, masks, movable_exclusion_mask=exclusion)
        assert cal.ready
        estimates.append(cal.bbox_top_height('stove'))
        assert cal.status()['structure_stage_bounds']['stove']['raw']['max_xyz'][2] > .29
    assert estimates == pytest.approx([.30, .10], abs=1e-6)
    np.testing.assert_array_equal(frame.depth_m, raw_depth)
    assert pot.sum() == 100


def test_workspace_preserves_raw_shape_but_locks_clean_top_and_releases_samples():
    frame,masks,exclude=frame_and_masks();cal=calibrator()
    for _ in range(3): cal.update(frame,masks,movable_exclusion_mask=exclude)
    assert cal.ready
    assert cal.bbox_top_height('stove')==pytest.approx(.10,abs=1e-6)
    points=cal.structural_surface_points(.01)['stove']
    # Disconnected content may be removed by the pre-existing DBSCAN; raw
    # calibration samples nevertheless retain the original high points.
    assert cal.status()['structure_stage_bounds']['stove']['raw']['max_xyz'][2] > .29
    cal.release_surface_points()
    cal.update(frame,masks,movable_exclusion_mask=np.ones((40,40),bool))
    assert cal.bbox_top_height('stove')==pytest.approx(.10,abs=1e-6)


def test_fully_occluded_structure_holds_calibration_until_clean_view():
    frame,masks,exclude=frame_and_masks(True);cal=calibrator()
    for _ in range(6): cal.update(frame,masks,movable_exclusion_mask=exclude)
    assert not cal.ready
    assert cal.bbox_top_status('stove')['state']=='insufficient_clean_points'
    assert len(cal._countertop_samples)<=3
    _,_,exclude=frame_and_masks()
    for _ in range(3): cal.update(frame,masks,movable_exclusion_mask=exclude)
    assert cal.ready


def test_local_height_cap_moves_with_container_instead_of_world_ceiling():
    top=BBoxTopCalibrator()
    for origin in [1.,1.2,1.5]:
        world=np.full(100,origin+.2)
        top.observe(world-origin,100)
    for origin in [1.,2.]:
        box=WorldAABB('pot','pot',np.array([0,0,origin]),np.array([1,1,origin+.5]),100)
        corrected=lower_bbox_top(box,origin+top.upper_m)
        assert corrected.max_xyz[2]==pytest.approx(origin+.2)
        assert corrected.min_xyz[2]==origin


def test_production_uses_same_corrected_aabb_for_graph_and_status():
    source=(ROOT/'src/probabilistic_voxel_sg/runtime/node.py').read_text()
    tree=ast.parse(source)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
           and n.func.id=='lower_bbox_top']
    assert len(calls)==2  # fixed structures and movable objects
    assert 'movable_exclusion_mask=calibration_exclusion' in source
    assert 'Start fresh movable tracking on the next RGB-D frame' in source
