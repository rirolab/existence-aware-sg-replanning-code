"""Exercise the calibration status payload without starting ROS or models."""
import ast
import __future__
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest


SOURCE = Path(__file__).resolve().parents[2] / "src/probabilistic_voxel_sg/runtime/node.py"


def test_calibration_reports_actual_runtime_thresholds():
    path = Path(__file__).resolve().parents[2] / "src/probabilistic_voxel_sg/runtime/node.py"
    tree = ast.parse(path.read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "_publish_calibrating_status")
    payload = next(node.value for node in ast.walk(method)
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "payload" for target in node.targets))
    thresholds = next(value for key, value in zip(payload.keys, payload.values)
                      if isinstance(key, ast.Constant) and key.value == "detection_thresholds")
    expression = compile(ast.Expression(thresholds), str(path), "eval")
    for detector, registration in [(0.4, 0.38), (0.51, 0.62), (None, 0.4)]:
        assert eval(expression, {
            "detector_box_threshold": detector,
            "registration_config": SimpleNamespace(minimum_new_object_score=registration),
        }) == {"detector_box_threshold": detector, "registration_new_object_score": registration}


@pytest.mark.parametrize("stage", ["head", "workspace", "transition"])
@pytest.mark.parametrize("reported_threshold", [0.4, 0.53, None])
def test_all_calibration_calls_bind_and_use_only_available_results(stage, reported_threshold):
    """Execute all real call expressions against the real publisher signature.

    No perception result exists during head calibration. Keep the mandatory
    keyword arguments so missing arguments cannot be hidden by a loose mock.
    """
    tree = ast.parse(SOURCE.read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "_publish_calibrating_status")
    calls = sorted((node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == method.name),
                   key=lambda node: node.lineno)
    assert len(calls) == 3
    stub = copy.deepcopy(method)
    stub.body = [ast.Return(value=ast.Name(id="detector_box_threshold", ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[stub], type_ignores=[]))
    env = {}
    exec(compile(module, str(SOURCE), "exec", flags=__future__.annotations.compiler_flag), env)
    publisher = env[method.name]
    env.update(
        self=SimpleNamespace(_publish_calibrating_status=lambda **kwargs: publisher(None, **kwargs)),
        rgb_message=object(), rgb=object(), review_image_path=None,
        robot_head_excluded_depth_pixels=0, robot_body_geometry_excluded_pixels=0,
        model_rgb_exclusion=None, pipeline_diagnostics={}, calibration_timings={},
        rgb_decode_ms=1.0, frame_prepare_ms=2.0, query_projection_ms=3.0,
        perception_round_trip_ms=4.0, started=0.0, stage_started=0.0,
        perf_counter=lambda: 1.0,
    )
    if stage != "head":
        env["perception"] = SimpleNamespace(
            detector_box_threshold=reported_threshold, server_stage_timings_ms={})
    call = calls[["head", "workspace", "transition"].index(stage)]
    actual = eval(compile(ast.Expression(call), str(SOURCE), "eval"), env)
    assert actual == (None if stage == "head" else reported_threshold)
