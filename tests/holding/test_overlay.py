import numpy as np

from probabilistic_voxel_sg.holding import draw_oak_gripper_evidence_overlay


def test_overlay_marks_gripper_and_object_intersection():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    gripper = np.zeros((20, 20), dtype=bool)
    object_mask = np.zeros_like(gripper)
    gripper[5:12, 5:12] = True
    object_mask[8:15, 8:15] = True

    result = draw_oak_gripper_evidence_overlay(image, gripper, [{
        "mask": object_mask, "bbox_xyxy": [100, 100, 115, 115],
        "label": "pot", "overlap_ratio": 0.2,
    }])

    assert tuple(result[6, 6]) == (0, 153, 153)
    assert result[9, 9, 2] > 200
