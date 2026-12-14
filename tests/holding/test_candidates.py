import numpy as np

from probabilistic_voxel_sg.holding.candidates import (
    build_external_oak_grasp_mask_candidate,
    build_wrist_projected_contact_candidate,
)


def test_wrist_candidate_preserves_direct_contact_geometry():
    shape = (20, 30)
    object_mask = np.zeros(shape, dtype=bool)
    left_band = np.zeros(shape, dtype=bool)
    right_band = np.zeros(shape, dtype=bool)
    corridor = np.zeros(shape, dtype=bool)
    left_band[8:12, 8:11] = True
    right_band[8:12, 19:22] = True
    corridor[7:13, 10:20] = True
    object_mask[8:12, 9:21] = True
    depth = np.full(shape, 0.15, dtype=np.float32)

    candidate = build_wrist_projected_contact_candidate(
        object_id="pot-1", label="big aluminum pot", projected_object_mask=object_mask,
        left_contact_band=left_band, right_contact_band=right_band,
        jaw_corridor_mask=corridor, depth_m=depth, projection_valid=True,
        corridor_options={"min_overlap_pixels": 4, "min_object_overlap_ratio": 0.05},
    )

    assert candidate["source"] == "wrist_projected_contact"
    assert candidate["wrist_contact"]["bilateral"]
    assert candidate["wrist_contact"]["contact_source"] == "direct_finger_contact"


def test_oak_candidate_exposes_expanded_overlap_without_identity_authority():
    grasp = np.zeros((20, 20), dtype=bool)
    object_mask = np.zeros_like(grasp)
    robot = np.zeros_like(grasp)
    grasp[5:7, 5:7] = True
    object_mask[9:12, 9:12] = True
    robot[9:12, 9:12] = True

    candidate = build_external_oak_grasp_mask_candidate(
        object_id="pot-1", label="big aluminum pot", grasp_mask=grasp,
        pre_occlusion_object_mask=object_mask, robot_mask=robot,
        overlap_options={"dilation_px": 5, "min_overlap_ratio": 0.20, "min_overlap_pixels": 2},
    )

    assert candidate["source"] == "external_oak_grasp_mask"
    assert candidate["oak_overlap"]["accepted"]
    assert candidate["oak_overlap"]["predicted_expanded_overlap_ratio"] > 0.20
