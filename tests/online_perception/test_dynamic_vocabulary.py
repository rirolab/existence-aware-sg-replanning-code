import json
import struct

import numpy as np
import pytest

from probabilistic_voxel_sg.perception.online.client import LivePerceptionClient
from probabilistic_voxel_sg.perception.online.runtime import LivePerceptionEngine


def engine_without_models():
    engine = object.__new__(LivePerceptionEngine)
    engine._frame_index = 90
    engine._request_session = None
    engine._request_vocabulary = None
    engine._retired_sessions = set()
    return engine


def test_calibration_threshold_override_does_not_persist_to_runtime():
    engine = engine_without_models()
    engine.configure_request(["countertop"], "calibration")
    calls = []
    class Detector:
        def detect(self, image, vocabulary, **kwargs):
            calls.append(kwargs)
            raise RuntimeError("detector reached")
    engine.detector = Detector()
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="detector reached"):
        engine.infer(image, detector_box_threshold=.2)
    engine.configure_request(["apple"], "calibration", 1)
    with pytest.raises(RuntimeError, match="detector reached"):
        engine.infer(image)
    assert calls == [{"box_threshold": .2}, {}]


def test_new_prompt_session_resets_tracking_index_without_reloading_models():
    engine = engine_without_models()
    sentinel = object()
    engine.segmenter = sentinel
    engine.configure_request(["potato"], "first")
    assert engine._frame_index == 0
    engine._frame_index = 8
    engine.configure_request(["potato"], "first")
    assert engine._frame_index == 8
    engine.configure_request(["tomato"], "first", 1)
    assert engine._frame_index == 0
    with pytest.raises(ValueError, match="transition once"):
        engine.configure_request(["bowl"], "first", 2)
    engine.configure_request(["tomato"], "second")
    assert engine._frame_index == 0 and engine.segmenter is sentinel
    with pytest.raises(ValueError, match="retired"):
        engine.configure_request(["potato"], "first")
    class Detector:
        def detect(self, image, vocabulary):
            assert vocabulary == ("tomato",)
            raise RuntimeError("correct prompt reached detector")
    engine.detector = Detector()
    with pytest.raises(RuntimeError, match="correct prompt"):
        engine.infer(np.zeros((2, 2, 3), dtype=np.uint8))


@pytest.mark.parametrize("vocabulary", [[], [""], ["a", "a"], "potato", [None]])
def test_invalid_vocabulary_rejected(vocabulary):
    with pytest.raises(ValueError):
        engine_without_models().configure_request(vocabulary, "s")


@pytest.mark.parametrize("ack", [True, False])
def test_client_requires_prompt_and_session_ack(monkeypatch, ack):
    response = {"instances": []}
    if ack:
        response.update(applied_vocabulary=["potato"], session_id="s", vocabulary_revision=0)
    encoded = json.dumps(response).encode()
    class Connection:
        data = struct.pack("!I", len(encoded)) + encoded
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def sendall(self, request):
            payload = json.loads(request[4:])
            assert (payload["vocabulary"] == ["potato"] and payload["session_id"] == "s"
                    and payload["vocabulary_revision"] == 0)
        def recv(self, n):
            data, self.data = self.data[:n], self.data[n:]
            return data
    monkeypatch.setattr("socket.create_connection", lambda *args, **kwargs: Connection())
    client = LivePerceptionClient(vocabulary=("potato",), session_id="s")
    if ack:
        assert client.infer(np.zeros((8, 8, 3), dtype=np.uint8), frame_key="1").observations == ()
    else:
        with pytest.raises(RuntimeError, match="not acknowledged"):
            client.infer(np.zeros((8, 8, 3), dtype=np.uint8), frame_key="1")
