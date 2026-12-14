import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.occupancy import (
    UnassociatedVoxelState,
    ZLikelihoodLookup,
    evaluate_unassociated_old_voxels,
)
from probabilistic_voxel_sg.mapping.submap import ObjectSubmap


def _snapshot():
    submap = ObjectSubmap("banana_0001", "banana", voxel_size_m=0.1)
    for sequence_id in (0, 1):
        submap.integrate_surface(
            np.asarray([[0.01, 0.01, 1.01]]),
            np.asarray([[10, 20, 30]], dtype=np.uint8),
            np.eye(4),
            sequence_id=sequence_id,
        )
    return submap.snapshot()


def _frame(depth_m: float) -> RGBDFrame:
    return RGBDFrame(
        rgb=np.zeros((5, 5, 3), dtype=np.uint8),
        depth_m=np.full((5, 5), depth_m, dtype=np.float32),
        intrinsics=CameraIntrinsics(10.0, 10.0, 2.0, 2.0, 5, 5),
        pose=CameraPose.identity(),
        timestamp_s=0.0,
        frame_id="camera",
    )


def _lookup() -> ZLikelihoodLookup:
    return ZLikelihoodLookup(
        depth_edges_m=np.asarray([-0.01, 0.01]),
        color_edges_rgb=np.asarray([0.0, 510.0]),
        log_likelihood_ratio=np.asarray([[-2.0], [1.0], [3.0]]),
        occlusion_threshold_m=0.03,
    )


def _evaluate(depth_m: float, *, head_mask=None, lookup=None):
    return evaluate_unassociated_old_voxels(
        _snapshot(),
        _frame(depth_m),
        T_world_object=np.eye(4),
        head_exclusion_mask=head_mask,
        lookup=lookup,
    )


def test_classifies_matching_depth_as_exists():
    result = _evaluate(1.01)

    assert result.states == (UnassociatedVoxelState.EXISTS,)
    assert result.evidence_eligible_voxel_count == 1


def test_classifies_front_depth_as_occluded():
    result = _evaluate(0.50)

    assert result.states == (UnassociatedVoxelState.OCCLUDED,)
    assert result.evidence_eligible_voxel_count == 0


def test_classifies_rear_depth_as_absent():
    result = _evaluate(1.50)

    assert result.states == (UnassociatedVoxelState.ABSENT,)
    assert result.evidence_eligible_voxel_count == 1


def test_classifies_invalid_depth_and_head_roi_separately():
    invalid = _evaluate(float("nan"))
    head_mask = np.zeros((5, 5), dtype=bool)
    head_mask[2, 2] = True
    head_excluded = _evaluate(1.01, head_mask=head_mask)

    assert invalid.states == (UnassociatedVoxelState.SENSOR_INVALID,)
    assert head_excluded.states == (UnassociatedVoxelState.HEAD_EXCLUDED,)


def test_reports_out_of_view_voxels():
    result = evaluate_unassociated_old_voxels(
        _snapshot(),
        _frame(1.01),
        T_world_object=np.asarray([
            [1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]),
        head_exclusion_mask=None,
    )

    assert result.states == ()
    assert result.state_count(UnassociatedVoxelState.OUT_OF_VIEW) == 1


def test_lookup_evaluates_only_exists_and_absent_states():
    lookup = _lookup()
    exists = _evaluate(1.01, lookup=lookup)
    absent = _evaluate(1.50, lookup=lookup)
    occluded = _evaluate(0.50, lookup=lookup)
    invalid = _evaluate(float("nan"), lookup=lookup)
    head_mask = np.zeros((5, 5), dtype=bool)
    head_mask[2, 2] = True
    head_excluded = _evaluate(1.01, head_mask=head_mask, lookup=lookup)

    np.testing.assert_allclose(exists.g_log_odds, [1.0])
    np.testing.assert_allclose(absent.g_log_odds, [-2.0])
    np.testing.assert_array_equal(occluded.g_log_odds, [0.0])
    np.testing.assert_array_equal(invalid.g_log_odds, [0.0])
    np.testing.assert_array_equal(head_excluded.g_log_odds, [0.0])
    assert exists.g_evaluated_voxel_count == 1
    assert occluded.g_evaluated_voxel_count == 0


def test_likelihood_residual_uses_projected_pixel_not_patch_median():
    """A neighbouring background must not replace the reference-pixel depth."""
    frame = _frame(1.0)
    depth = np.array(frame.depth_m, copy=True)
    # The stored representative point projects to pixel (2, 2).  A 3x3
    # median would return 1.0 m; the likelihood path must read 1.5 m here.
    depth[2, 2] = 1.5
    frame = RGBDFrame(
        rgb=frame.rgb, depth_m=depth, intrinsics=frame.intrinsics,
        pose=frame.pose, timestamp_s=frame.timestamp_s, frame_id=frame.frame_id,
    )
    result = evaluate_unassociated_old_voxels(
        _snapshot(), frame, T_world_object=np.eye(4),
        head_exclusion_mask=None,
    )

    # Residuals use the measured surface point at 1.01 m, not the 1.05 m cell centre.
    np.testing.assert_allclose(result.residual_m, [-0.49], atol=1e-6)
    assert result.states == (UnassociatedVoxelState.ABSENT,)


def test_likelihood_occlusion_state_uses_its_configured_gate():
    # The legacy depth heuristic would call 5 cm foreground an occlusion,
    # but a likelihood configured with a 7.5 cm gate must still evaluate it.
    lookup = ZLikelihoodLookup(
        depth_edges_m=np.asarray([-0.01, 0.01]),
        color_edges_rgb=np.asarray([0.0, 510.0]),
        log_likelihood_ratio=np.asarray([[-2.0], [1.0], [3.0]]),
        occlusion_threshold_m=0.075,
    )
    result = _evaluate(0.96, lookup=lookup)

    assert result.residual_m[0] == pytest.approx(0.05)
    assert result.states == (UnassociatedVoxelState.EXISTS,)
    assert result.evidence_eligible_voxel_count == 1
