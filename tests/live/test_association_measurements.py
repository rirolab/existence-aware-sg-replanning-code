"""Unit tests for unthresholded association diagnostics."""

import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.registry.association import (
    bbox_overlap_over_smaller_box,
    cosine_similarity,
)


class AssociationMeasurementTest(unittest.TestCase):
    def test_partial_overlap_is_continuous(self) -> None:
        first = np.asarray((0.0, 0.0, 10.0, 10.0))
        self.assertAlmostEqual(
            bbox_overlap_over_smaller_box(first, (5.0, 0.0, 15.0, 10.0)),
            0.5,
        )

    def test_cosine_similarity_preserves_low_and_high_values(self) -> None:
        self.assertAlmostEqual(
            cosine_similarity(np.asarray((1.0, 0.0)), np.asarray((1.0, 0.0))),
            1.0,
        )
        self.assertAlmostEqual(
            cosine_similarity(np.asarray((1.0, 0.0)), np.asarray((0.0, 1.0))),
            0.0,
        )
        self.assertIsNone(cosine_similarity(None, np.asarray((1.0, 0.0))))


if __name__ == "__main__":
    unittest.main()
