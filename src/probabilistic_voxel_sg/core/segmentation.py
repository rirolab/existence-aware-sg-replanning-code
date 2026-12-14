"""Instance segmentation contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detection import Detection2D


@dataclass(frozen=True)
class InstanceMask:
    """Boolean image mask linked to the detection that prompted it."""

    detection: Detection2D
    mask: np.ndarray

    def __post_init__(self) -> None:
        mask = np.array(self.mask, dtype=bool, copy=True)
        if mask.ndim != 2:
            raise ValueError("instance mask must have shape (height, width)")
        if not mask.any():
            raise ValueError("instance mask must contain at least one pixel")
        mask.setflags(write=False)
        object.__setattr__(self, "mask", mask)

    @property
    def area_pixels(self) -> int:
        return int(np.count_nonzero(self.mask))
