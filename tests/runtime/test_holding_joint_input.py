from types import SimpleNamespace

from probabilistic_voxel_sg.holding.joint_input import named_joint_position


def test_named_joint_position_selects_the_configured_joint_only():
    message = SimpleNamespace(
        name=["other_joint", "gripper_r_joint1"], position=[0.4, 0.7]
    )

    assert named_joint_position(message, "gripper_r_joint1") == 0.7
    assert named_joint_position(message, "missing") is None


def test_named_joint_position_rejects_missing_or_nonfinite_values():
    assert named_joint_position(SimpleNamespace(name=[], position=[]), "joint") is None
    message = SimpleNamespace(name=["joint"], position=[float("nan")])
    assert named_joint_position(message, "joint") is None
