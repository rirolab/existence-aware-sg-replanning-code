import numpy as np

from probabilistic_voxel_sg.runtime.node import relocation_snap


def test_confirmed_far_association_snaps_to_measurement():
    snap, pending = relocation_snap(np.array([.5, -.7, 1.]), np.array([.7, .06, .98]), None,
                                    confirmed=True, pose_weight=.4)
    assert snap and pending is None


def test_single_far_track_measurement_waits_for_a_repeat():
    here, there = np.array([.7, .06, .98]), np.array([.7, -.5, 1.])
    snap, pending = relocation_snap(there, here, None, confirmed=False, pose_weight=.4)
    assert not snap and np.allclose(pending, there)
    snap, pending = relocation_snap(there + .01, here, pending, confirmed=False, pose_weight=.4)
    assert snap and pending is None
    # A different far value (depth outlier) does not confirm the first.
    _, pending = relocation_snap(there, here, None, confirmed=False, pose_weight=.4)
    snap, _ = relocation_snap(there + .2, here, pending, confirmed=False, pose_weight=.4)
    assert not snap


def test_small_moves_and_zero_weight_keep_the_filter():
    here = np.array([.7, .06, .98])
    assert relocation_snap(here + .05, here, None, confirmed=True, pose_weight=1.) == (False, None)
    snap, _ = relocation_snap(here + .5, here, None, confirmed=True, pose_weight=0.)
    assert not snap
