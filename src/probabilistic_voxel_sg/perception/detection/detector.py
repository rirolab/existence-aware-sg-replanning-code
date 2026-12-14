"""Backend-neutral detection boundary."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D


class OpenVocabularyDetector(Protocol):
    def detect(
        self, image_rgb: np.ndarray, vocabulary: Sequence[str]
    ) -> list[Detection2D]:
        """Detect vocabulary items in one uint8 RGB image."""
