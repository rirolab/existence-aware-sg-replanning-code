"""Exact mask preservation through codecs and the real TCP client/server path."""
import base64
import json
import socketserver
import struct
import threading
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from probabilistic_voxel_sg.perception.online.mask_codec import encode_packed_mask, decode_mask
from probabilistic_voxel_sg.perception.online.client import LivePerceptionClient, _receive_exact
from probabilistic_voxel_sg.perception.online.server import _response


class MaskTransportTest(unittest.TestCase):
    def test_exact_roundtrip_including_padding_and_noncontiguous_arrays(self):
        rng = np.random.default_rng(17)
        for mask in (np.zeros((7, 13), bool), np.ones((7, 13), bool),
                     rng.random((31, 45)) > .5,
                     (rng.random((30, 40)) > .5)[:, ::2]):
            np.testing.assert_array_equal(decode_mask(encode_packed_mask(mask), mask.shape), mask)

    def test_shape_and_truncated_payload_rejected(self):
        payload = encode_packed_mask(np.ones((7, 13), bool))
        with self.assertRaises(ValueError):
            decode_mask(payload, (13, 7))
        payload['data'] = base64.b64encode(b'x').decode('ascii')
        with self.assertRaises(ValueError):
            decode_mask(payload)

    def test_legacy_png(self):
        mask = np.eye(7, dtype=bool)
        ok, data = cv2.imencode('.png', mask.astype('uint8') * 255)
        self.assertTrue(ok)
        np.testing.assert_array_equal(decode_mask(base64.b64encode(data).decode('ascii')), mask)

    def test_tcp_request_and_response_preserve_masks(self):
        mask = np.random.default_rng(10).random((31, 45)) > .6
        seen = {}
        def infer(rgb, *, feature_query_masks):
            seen.update(feature_query_masks)
            return SimpleNamespace(
                stage_timings_ms={}, query_features={}, query_support_pixels={},
                instances=[SimpleNamespace(
                    track=SimpleNamespace(track_id=1, label='pot', bbox_xyxy=(0, 0, 45, 31),
                                          box_xyxy=(0, 0, 45, 31), tracking_score=.9),
                    detector_score=.9, mask=mask, dino_feature=np.ones(4))],
                person_mask=SimpleNamespace(mask=~mask, state='ON', person_count=1,
                                            inference_ms=0, error=None))
        engine = SimpleNamespace(
            infer=infer,
            config=SimpleNamespace(detector_thresholds=SimpleNamespace(box_threshold=.30)),
        )
        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                size = struct.unpack('!I', _receive_exact(self.request, 4))[0]
                request = json.loads(_receive_exact(self.request, size))
                data = json.dumps(_response(engine, request)).encode()
                self.request.sendall(struct.pack('!I', len(data)) + data)
        with socketserver.TCPServer(('127.0.0.1', 0), Handler) as server:
            worker = threading.Thread(target=server.handle_request)
            worker.start()
            try:
                result = LivePerceptionClient(port=server.server_address[1]).infer(
                    np.zeros((31, 45, 3), np.uint8), frame_key='test',
                    feature_query_masks={'pot': mask})
            finally:
                worker.join(timeout=5)
        np.testing.assert_array_equal(seen['pot'], mask)
        np.testing.assert_array_equal(result.observations[0].mask, mask)
        np.testing.assert_array_equal(result.person_mask, ~mask)
        self.assertEqual(result.detector_box_threshold, .30)


if __name__ == '__main__':
    unittest.main()
