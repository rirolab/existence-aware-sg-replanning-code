import numpy as np
from probabilistic_voxel_sg.core import CameraIntrinsics
from probabilistic_voxel_sg.holding.grasp_geometry import measure_grasp_geometry
from probabilistic_voxel_sg.holding.grasp_geometry import inner_surface_tree


def test_jaw_overlap_uses_current_points_and_counts_offscreen_as_unsupported():
    mask = np.zeros((10, 10), bool)
    mask[4:7, 4:7] = True
    context = dict(jaw_corridor=mask, wrist_from_world=np.eye(4),
                   intrinsics=CameraIntrinsics(5, 5, 5, 5, 10, 10))
    result = measure_grasp_geometry(np.array([[0, 0, 1], [10, 0, 1]]), context)
    assert result['jaw_overlap_ratio'] == .5
    assert result['jaw_point_count'] == 1
    assert measure_grasp_geometry(None, context) == {'available': False}
    assert measure_grasp_geometry([[0, 0, 1]], None) == {'available': False}


def test_inward_surface_distance_is_measured_not_inferred_from_image_overlap():
    left=np.array([[-.02,0,1],[-.01,0,1]])
    right=np.array([[.01,0,1],[.02,0,1]])
    tree=inner_surface_tree(left,right)
    assert abs(tree.query([0,0,1])[0]-.01)<1e-9
    context=dict(jaw_corridor=np.ones((10,10),bool), wrist_from_world=np.eye(4),
                 intrinsics=CameraIntrinsics(5,5,5,5,10,10), inner_surface_tree=tree)
    result=measure_grasp_geometry(np.array([[0,0,1]]),context)
    assert abs(result['inner_finger_surface_distance_m']-.01)<1e-9
