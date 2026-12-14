import numpy as np

from probabilistic_voxel_sg.holding.oak_overlap import (
    measure_grasp_overlap,
    measure_preocclusion_grasp_overlap,
)


def test_raw_grasp_overlap_reports_pixels_ratio_and_acceptance():
    grasp = np.zeros((10, 10), dtype=bool)
    region = np.zeros_like(grasp)
    grasp[3:6, 3:6] = True
    region[4:8, 4:8] = True

    result = measure_grasp_overlap(grasp, region, min_overlap_ratio=0.20, min_overlap_pixels=4)

    assert result == {
        "available": True,
        "object_pixels": 16,
        "overlap_pixels": 4,
        "overlap_ratio": 0.25,
        "accepted": True,
    }


def test_preocclusion_measure_requires_expanded_grasp_and_robot_overlap():
    grasp = np.zeros((20, 20), dtype=bool)
    predicted = np.zeros_like(grasp)
    robot = np.zeros_like(grasp)
    grasp[5:7, 5:7] = True
    predicted[9:12, 9:12] = True
    robot[9:12, 9:12] = True

    accepted = measure_preocclusion_grasp_overlap(
        grasp, predicted, robot, dilation_px=5, min_overlap_ratio=0.20, min_overlap_pixels=2
    )
    assert not accepted["raw_overlap"]["accepted"]
    assert accepted["expanded_overlap"]["accepted"]
    assert accepted["robot_occlusion"]["accepted"]
    assert accepted["accepted"]

    robot.fill(False)
    rejected = measure_preocclusion_grasp_overlap(
        grasp, predicted, robot, dilation_px=5, min_overlap_ratio=0.20, min_overlap_pixels=2
    )
    assert not rejected["accepted"]
