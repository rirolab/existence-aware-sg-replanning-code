import threading
import unittest

import numpy as np

from probabilistic_voxel_sg.perception.online.runtime import LivePerceptionEngine


class _Tracker:
    def __init__(self, sam_started):
        self._sam_started = sam_started

    def associate(self, image_bgr, detections, *, frame_index):
        if not self._sam_started.wait(timeout=0.3):
            raise AssertionError("MobileSAM did not start while MASA was running")
        self.frame_index = frame_index
        return []


class _Segmenter:
    def __init__(self, sam_started):
        self._sam_started = sam_started

    def segment(self, image_rgb, detections):
        self._sam_started.set()
        return []


class ParallelMasaSamTest(unittest.TestCase):
    def test_masa_and_mobile_sam_start_without_waiting_for_each_other(self):
        engine = object.__new__(LivePerceptionEngine)
        event = threading.Event()
        engine.tracker = _Tracker(event)
        engine.segmenter = _Segmenter(event)
        engine._frame_index = 12

        tracks, masks, masa_ms, sam_ms, parallel_ms = engine._associate_and_segment(
            np.zeros((8, 8, 3), dtype=np.uint8), []
        )

        self.assertEqual((tracks, masks), ([], []))
        self.assertEqual(engine.tracker.frame_index, 12)
        self.assertEqual(engine._frame_index, 13)
        self.assertGreaterEqual(masa_ms, 0.0)
        self.assertGreaterEqual(sam_ms, 0.0)
        self.assertGreaterEqual(parallel_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
