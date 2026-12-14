"""Disk-only debug reduction must preserve full live state and mode switching."""
import ast
import copy
import csv
import json
from pathlib import Path

from probabilistic_voxel_sg.runtime.status_log import StatusRunLogger, minimal_status_record


def payload():
    return dict(frame_index=1, timestamp_s=1., processing_ms=42.,
        debug_images_enabled=False, debug_capture={'enabled': False},
        timings_ms={'geometry_receptacle_filter_ms': 10.},
        objects=[dict(object_id='pot', label='pot', observed=False,
            position_world_m=[0, 0, 1], existence_probability=.8,
            negative_existence_evidence=-1., geometry_update_reason='missing',
            empirical_object_evidence_gated=False, local_active_voxel_count=5,
            current_bbox_xyxy=[1, 2, 3, 4], world_aabb={'min_xyz': [0, 0, 0]},
            unassociated_voxel_evaluation={'stored_voxel_count': 5})],
        holding_gate={'state': 'HELD', 'held_object_id': 'pot', 'held_probability': .9,
            'confirmation_margin': .3, 'belief': {'candidates': [{'raw': 'large'}]}},
        scene_graph=[{'child': 'pot', 'parent': 'gripper', 'relation': 'held_by',
                      'score': .9, 'features': {'large': 'diagnostics'}}],
        workspace_calibration={'ready': True, 'reason': 'ok', 'last_frame_diagnostics': {'large': 'data'}},
        detection_observations=[{'mask': 'large'}], empirical_ism_shadow=[{'large': 'data'}],
        association_measurements=[{'large': 'data'}], review_rgb_jpeg='frames/old.jpg')


def test_summary_preserves_decisions_but_does_not_mutate_live_payload():
    live = payload()
    original = copy.deepcopy(live)
    result = minimal_status_record(live)
    assert live == original
    assert result['log_detail'] == 'minimal'
    for key in ('detection_observations', 'association_measurements', 'review_rgb_jpeg', 'empirical_ism_shadow'):
        assert key not in result
    assert 'features' not in result['scene_graph'][0]
    assert 'belief' not in result['holding_gate']
    assert result['holding_gate']['held_object_id'] == 'pot'
    assert result['objects'][0]['negative_existence_evidence'] == -1.
    assert 'current_bbox_xyxy' not in result['objects'][0]
    assert result['workspace_calibration'] == {'ready': True, 'reason': 'ok'}
    assert result['timings_ms'] == live['timings_ms']


def test_off_on_off_retains_summaries_and_only_writes_full_csv_when_on(tmp_path):
    scene = tmp_path / 'scene.json'
    scene.write_text('{}')
    policy = tmp_path / 'policy.yaml'
    policy.write_text('{}')
    logger = StatusRunLogger(tmp_path / 'runs', scene_config=scene, registration_config=policy)
    live = payload()
    for index, detailed in enumerate((False, True, False)):
        live.update(frame_index=index, debug_images_enabled=detailed, debug_capture={'enabled': detailed})
        original = copy.deepcopy(live)
        logger.write(live, detailed=detailed)
        assert live == original
    logger.close()
    rows = [json.loads(s) for s in (logger.run_dir / 'status.jsonl').read_text().splitlines()]
    assert [row.get('log_detail', 'full') for row in rows] == ['minimal', 'full', 'minimal']
    assert 'detection_observations' in rows[1]
    assert rows[0]['objects'][0]['existence_probability'] == .8
    with (logger.run_dir / 'objects.csv').open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 1 and csv_rows[0]['frame_index'] == '1'
    assert not list(logger.run_dir.rglob('*.jpg'))


def test_runtime_gates_detail_writers_but_publishes_full_payload():
    source = Path(__file__).resolve().parents[2] / 'src/probabilistic_voxel_sg/runtime/node.py'
    tree = ast.parse(source.read_text())
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    for target in ('self._holding_telemetry.write_frame',):
        matches = [n for n in calls if ast.unparse(n.func) == target]
        assert len(matches) == 1
        ancestor = matches[0]
        while ancestor in parents:
            ancestor = parents[ancestor]
            if isinstance(ancestor, ast.If) and 'self._debug_images_enabled' in ast.unparse(ancestor.test):
                break
        else:
            raise AssertionError(f'{target} must be gated by debug mode')
    writes = [n for n in calls if ast.unparse(n.func) == 'self._status_log.write']
    assert len(writes) == 2
    for call in writes:
        # Full status only in debug mode or with the explicit --full-status-log.
        assert any(k.arg == 'detailed' and ast.unparse(k.value) == 'self._debug_images_enabled or args.full_status_log'
                   for k in call.keywords)
    publishes = [ast.unparse(n) for n in calls if ast.unparse(n.func) == 'self._status_publisher.publish']
    assert any('json.dumps(payload)' in s for s in publishes)
    assert any(ast.unparse(n) == 'self._publish_status(status_payload)' for n in calls)
    assert any(ast.unparse(n) == 'self._publish_status(payload)' for n in calls)
