"""Exercise the actual nested runtime methods without loading ROS or models."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
from threading import Lock
import unittest
from unittest.mock import Mock
import numpy as np
from probabilistic_voxel_sg.core import CameraIntrinsics
from probabilistic_voxel_sg.holding.wrist_features import measure_wrist_object_geometry


class WristPreparationTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / 'src/probabilistic_voxel_sg/runtime/node.py'
        tree = ast.parse(path.read_text())
        methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name in ('_prepare_wrist_geometry', '_wrist_geometry_for_object')]
        namespace = dict(np=np, CameraIntrinsics=CameraIntrinsics,
                         measure_wrist_object_geometry=measure_wrist_object_geometry,
                         holding_gate_config=NS(wrist_input={'color_optical_frame': 'wrist',
                                                             'contact_tip_links': {}}),
                         args=NS(fixed_frame='world'),
                         resolve_transform_chain=lambda *a, **k: np.eye(4))
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
        cls = type('RuntimeMethods', (), {n.name: namespace[n.name] for n in methods})
        self.node = cls()
        self.node._wrist_lock = Lock()
        self.node._wrist_camera_info = NS(k=[10,0,2,0,10,2,0,0,1], width=5, height=5)
        self.node._wrist_depth_info = self.node._wrist_depth_to_color = None
        sample = NS(rgb_message=NS(header=NS(frame_id='wrist')), depth_message=object(), stamp_ns=100)
        self.node._wrist_rgbd_buffer = NS(nearest=Mock(return_value=sample))
        self.node._decode_wrist_compressed_depth = Mock(return_value=np.ones((5,5), np.float32))
        self.node._wrist_transforms_at_stamp = Mock(return_value={})

    def test_six_objects_share_one_decode_and_keep_individual_results(self):
        prepared = self.node._prepare_wrist_geometry(stamp_ns=100)
        for z in (1., 1.1, 1.2, 1.3, 1.4, 1.5):
            position = np.array([0., 0., z])
            raw, actual = self.node._wrist_geometry_for_object(
                object_position_world_m=position, prepared=prepared)
            expected = measure_wrist_object_geometry(object_position_world_m=position,
                **{k: v for k, v in prepared[1].items() if k not in ('jaw_corridor', 'jaw_polygon_uv', 'inner_surface_tree', 'finger_mask')})
            expected['one_shot_tf_edges_allowed'] = True
            self.assertEqual(actual, expected)
            raw['changed'] = True
        self.assertNotIn('changed', prepared[0])
        self.node._decode_wrist_compressed_depth.assert_called_once()
        self.node._wrist_transforms_at_stamp.assert_called_once()

    def test_next_frame_refreshes_and_missing_frame_never_uses_old_depth(self):
        first = self.node._prepare_wrist_geometry(stamp_ns=100)
        self.node._decode_wrist_compressed_depth.return_value = np.full((5,5), 2., np.float32)
        second = self.node._prepare_wrist_geometry(stamp_ns=200)
        self.assertEqual(first[1]['depth_m'][0,0], 1.)
        self.assertEqual(second[1]['depth_m'][0,0], 2.)
        self.node._wrist_rgbd_buffer.nearest.return_value = None
        missing = self.node._prepare_wrist_geometry(stamp_ns=300)
        raw, result = self.node._wrist_geometry_for_object(
            object_position_world_m=np.array([0.,0.,1.]), prepared=missing)
        self.assertFalse(result['available'])
        self.assertEqual(self.node._decode_wrist_compressed_depth.call_count, 2)


if __name__ == '__main__':
    unittest.main()
