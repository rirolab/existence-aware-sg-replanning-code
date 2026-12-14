"""Backend-neutral box-prompt segmentation boundary."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D, InstanceMask


class BoxPromptSegmenter(Protocol):
    def segment(
        self, image_rgb: np.ndarray, detections: Sequence[Detection2D]
    ) -> list[InstanceMask]:
        """Create one aligned instance mask for each supplied detection."""
