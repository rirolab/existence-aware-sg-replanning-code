from pathlib import Path

from probabilistic_voxel_sg.holding import load_holding_gate_config


def test_task2_10_holding_config_preserves_joint_and_evaluator_values():
    path = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "holding"
        / "holding_gate.yaml"
    )
    config = load_holding_gate_config(path)
    assert config.joint_topic == "/joint_states"
    assert config.joint_name == "gripper_r_joint1"
    assert config.closed_direction == "high"
    assert config.motion["settle_sec"] == 0.30
    assert config.motion["min_open_delta_rad"] == 0.08
    assert config.motion["open_position_threshold_rad"] == 0.45
    assert config.accumulating_belief.enable_relaxation is False
    assert config.evaluator.hold_probability_threshold == 0.75
    assert config.evaluator.oak_min_consecutive_frames == 2
    from probabilistic_voxel_sg.holding.contact_belief import ContactBeliefConfig
    assert config.contact_belief == ContactBeliefConfig()
    assert config.belief_mode == 'accumulating'
    assert config.accumulating_belief.carry_rate == 5.0
    assert config.accumulating_belief.confirm_probability == .8
    assert config.accumulating_belief.candidate_motion_mode
    assert config.accumulating_belief.candidate_pre_s == 3.0
    assert config.accumulating_belief.candidate_distance_m == .10
