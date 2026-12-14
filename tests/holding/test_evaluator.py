from probabilistic_voxel_sg.holding import HoldingEvaluator


def wrist_candidate(*, overlap=1.0, bilateral=True, left=0.1, right=0.1):
    return {
        "object_id": "onion",
        "class": "purple onion",
        "source": "wrist_projected_contact",
        "projection_valid": True,
        "wrist_contact": {
            "jaw_corridor_overlap": overlap,
            "bilateral": bilateral,
            "left_coverage": left,
            "right_coverage": right,
            "jaw_corridor_eligible": True,
        },
    }


def oak_candidate(*, overlap=0.7):
    return {
        "object_id": "bowl",
        "class": "green bowl",
        "source": "external_oak_grasp_mask",
        "oak_overlap": {"predicted_expanded_overlap_ratio": overlap},
    }


def weak_bowl_wrist_candidate():
    return {
        "object_id": "bowl",
        "class": "green bowl",
        "source": "wrist_projected_contact",
        "projection_valid": True,
        "wrist_contact": {
            "jaw_corridor_overlap": 0.0,
            "bilateral": False,
            "left_coverage": 0.001,
            "right_coverage": 0.0,
            "jaw_corridor_eligible": False,
        },
    }


def test_fresh_wrist_contact_confirms_held():
    evaluator = HoldingEvaluator()
    evaluator.begin_attempt("attempt-1")
    result = evaluator.observe([wrist_candidate(overlap=0.8)])
    assert result["state"] == "HELD"
    assert result["predicted_object_label"] == "purple onion"
    assert result["pose_update_gate_open"]


def test_duplicate_wrist_payload_does_not_add_evidence_twice():
    evaluator = HoldingEvaluator()
    evaluator.begin_attempt("attempt-1")
    first = evaluator.observe([wrist_candidate()])
    second = evaluator.observe([wrist_candidate()])
    assert first["fresh_observation_counts"]["onion"] == 1
    assert not second["last_update"]["wrist_observations"][0]["fresh"]
    assert second["anything_held_probability"] == first["anything_held_probability"]


def test_external_overlap_requires_wrist_identity_then_confirms_bowl():
    evaluator = HoldingEvaluator()
    evaluator.begin_attempt("bowl-attempt")
    evaluator.observe([oak_candidate()], observation_stamp_ns=100)
    candidate_only = evaluator.observe([oak_candidate()], observation_stamp_ns=200)
    assert candidate_only["state"] == "CANDIDATE"
    result = evaluator.observe(
        [weak_bowl_wrist_candidate(), oak_candidate()], observation_stamp_ns=300
    )
    assert result["state"] == "HELD"
    assert result["predicted_object_label"] == "green bowl"


def test_release_clears_attempt_belief():
    evaluator = HoldingEvaluator()
    evaluator.begin_attempt("attempt-1")
    evaluator.observe([wrist_candidate()])
    result = evaluator.end_attempt("release_settled")
    assert result["state"] == "EMPTY"
    assert result["anything_held_probability"] == 0.0
