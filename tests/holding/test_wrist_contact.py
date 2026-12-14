import numpy as np

from probabilistic_voxel_sg.holding.wrist_contact import (
    build_inner_finger_contact_bands,
    build_jaw_corridor,
    measure_jaw_corridor_overlap,
)


def test_inner_finger_bands_expand_only_toward_the_jaw_gap():
    left = np.zeros((20, 30), dtype=bool)
    right = np.zeros_like(left)
    left[6:14, 3:7] = True
    right[6:14, 23:27] = True

    bands = build_inner_finger_contact_bands(left, right, dilation_px=3)

    assert bands is not None
    assert np.any(bands["left"][:, 7:14])
    assert not np.any(bands["left"][:, :3])
    assert np.any(bands["right"][:, 16:23])
    assert not np.any(bands["right"][:, 27:])


def test_jaw_corridor_overlap_requires_valid_near_depth():
    left = np.zeros((20, 30), dtype=bool)
    right = np.zeros_like(left)
    left[6:14, 3:7] = True
    right[6:14, 23:27] = True
    bands = build_inner_finger_contact_bands(left, right, dilation_px=1)
    corridor = build_jaw_corridor(bands["left_inner_edge"], bands["right_inner_edge"], margin_px=0)
    object_mask = np.zeros_like(left)
    object_mask[8:12, 12:18] = True
    depth = np.full(left.shape, np.nan, dtype=np.float32)
    depth[object_mask] = 0.15

    result = measure_jaw_corridor_overlap(
        object_mask, corridor, depth, min_overlap_pixels=10, min_object_overlap_ratio=0.5
    )

    assert result["accepted"]
    assert result["depth_valid_ratio"] == 1.0
    assert result["depth_in_range_ratio"] == 1.0
