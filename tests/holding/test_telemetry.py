import json

from probabilistic_voxel_sg.holding import HoldingTelemetryWriter


def test_writer_persists_raw_candidates_without_a_decision(tmp_path):
    path = tmp_path / "holding_raw_features.jsonl"
    writer = HoldingTelemetryWriter(path)
    writer.write_frame(
        frame_index=4,
        stamp_ns=123,
        gate={"motion_state": "CLOSING"},
        candidates=[{"object_id": "pot-1", "wrist": {"visible": True}}],
    )
    writer.close()

    row = json.loads(path.read_text().strip())
    assert row["record_type"] == "holding_raw_feature_frame"
    assert row["frame_stamp_ns"] == 123
    assert row["candidates"][0]["object_id"] == "pot-1"
    assert "held_probability" not in row
