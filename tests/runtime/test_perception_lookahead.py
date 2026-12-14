from threading import Event

import pytest

from probabilistic_voxel_sg.runtime.latest_queue import LatestValueQueue
from probabilistic_voxel_sg.runtime.perception_lookahead import PerceptionLookahead
from probabilistic_voxel_sg.runtime.node import build_parser


def test_next_detection_overlaps_mapping_and_preserves_frame_pair():
    pipeline = PerceptionLookahead()
    started, mapping_done = Event(), Event()
    queue = LatestValueQueue()
    queue.put_latest(('rgb-old', 'depth-old'))
    queue.put_latest(('rgb-new', 'depth-new'))

    def detect():
        pair = queue.get(timeout_s=1)
        started.set()
        assert mapping_done.wait(timeout=2)
        return pair, {'frame_key': pair[0]}

    try:
        pipeline.start(detect)
        assert started.wait(timeout=2)  # inference already runs while owner maps k
        with pytest.raises(RuntimeError, match='already in flight'):
            pipeline.start(detect)
        mapping_done.set()
        pair, result = pipeline.take()
        assert pair == ('rgb-new', 'depth-new')
        assert result['frame_key'] == pair[0]
        assert not pipeline.pending
        assert queue.stats().dropped == 1
    finally:
        mapping_done.set()
        pipeline.close()


def test_failed_request_is_consumed_once_and_next_request_can_recover():
    pipeline = PerceptionLookahead()
    def fail():
        raise OSError('RPC failed')
    try:
        pipeline.start(fail)
        with pytest.raises(OSError, match='RPC failed'):
            pipeline.take()
        assert not pipeline.pending
        pipeline.start(lambda: 'next frame')
        assert pipeline.take() == 'next frame'
        with pytest.raises(RuntimeError, match='no perception'):
            pipeline.take()
    finally:
        pipeline.close()


def test_serial_mode_is_default_and_lookahead_is_opt_in():
    parser = build_parser()
    base = ['--scene-config', 'scene.json', '--registration-config', 'candidate.yaml']
    assert not parser.parse_args(base).perception_lookahead
    assert parser.parse_args(base + ['--perception-lookahead']).perception_lookahead


def test_runtime_prefetch_keeps_exact_rgb_depth_stamp_and_head_exclusion():
    # Runtime's ROS class is defined inside main. Compile only its pure worker
    # method, with fake transport; do not initialize ROS or any model server.
    import ast
    from pathlib import Path
    from time import perf_counter
    from types import MethodType, SimpleNamespace
    from queue import Empty
    import cv2
    import numpy as np
    from probabilistic_voxel_sg.geometry.input.rgb_rectification import RGBRectifier
    from probabilistic_voxel_sg.runtime import node

    tree = ast.parse(Path(node.__file__).read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_prefetch_perception')
    scope = dict(cv2=cv2, np=np, perf_counter=perf_counter, Empty=Empty,
                 RGBRectifier=RGBRectifier, args=SimpleNamespace(rgb_input_geometry='rect'))
    exec(compile(ast.Module(body=[method], type_ignores=[]), node.__file__, 'exec'), scope)
    bgr = np.full((16, 16, 3), 180, np.uint8)
    ok, encoded = cv2.imencode('.png', bgr)
    assert ok
    rgb_message = SimpleNamespace(data=encoded.tobytes(),
        header=SimpleNamespace(stamp=SimpleNamespace(sec=123, nanosec=456)))
    depth_message = object()
    queue = LatestValueQueue()
    queue.put_latest((rgb_message, depth_message, 12.))
    exclusion = np.zeros((16, 16), bool)
    exclusion[8:] = True
    result = object()
    def infer(image, **kwargs):
        np.testing.assert_array_equal(image[:8], bgr[:8])
        assert not image[8:].any()
        assert kwargs == dict(frame_key='123.000000456', feature_query_masks={})
        return result
    owner = SimpleNamespace(_queue=queue, _stop=Event(), _perception=SimpleNamespace(infer=infer))
    call = MethodType(scope['_prefetch_perception'], owner)
    matrix = [100., 0., 8., 0., 100., 8., 0., 0., 1.]
    info = SimpleNamespace(width=16, height=16, k=matrix,
                           p=[100., 0., 8., 0., 0., 100., 8., 0., 0., 0., 1., 0.])
    pair, prefetched = call(info, exclusion)
    assert pair == (rgb_message, depth_message, 12.)
    np.testing.assert_array_equal(prefetched[0], bgr)  # display/geometry RGB stays intact
    assert prefetched[3] is result
    owner._stop.set()
    assert call(info, exclusion) is None
