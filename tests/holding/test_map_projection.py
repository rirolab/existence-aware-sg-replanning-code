from types import SimpleNamespace
import numpy as np
from probabilistic_voxel_sg.holding.grasp_geometry import measure_map_projection


def test_map_projection_reports_regions_without_current_motion_fields():
    context=dict(wrist_from_world=np.eye(4),intrinsics=SimpleNamespace(
        fx=10,fy=10,cx=5,cy=5,width=11,height=11),jaw_corridor=np.ones((11,11),bool),
        finger_mask=np.zeros((11,11),bool))
    r=measure_map_projection(np.array([[0,0,1.]]),context)
    assert r['available'] and r['jaw_overlap_ratio']==1
    assert r['finger_overlap_ratio']==0 and r['polygons_uv']
    assert 'object_world_m' not in r
    assert not measure_map_projection(np.array([[0,0,-1.]]),context)['available']
    assert not measure_map_projection(np.array([[0,0,1.]]),None)['available']
