"""Shared image-mask operations for calibration and live geometry."""

import numpy as np


def dilate_foreground_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Expand a binary mask by a Chebyshev-radius square without OpenCV."""
    source = np.asarray(mask, dtype=bool)
    radius = int(radius_px)
    if radius < 0:
        raise ValueError("foreground margin must be non-negative")
    if radius == 0 or not np.any(source):
        return source.copy()
    padded = np.pad(source, radius, mode="constant", constant_values=False)
    expanded = np.zeros_like(source)
    height, width = source.shape
    for row_offset in range(2 * radius + 1):
        for column_offset in range(2 * radius + 1):
            expanded |= padded[
                row_offset:row_offset + height,
                column_offset:column_offset + width,
            ]
    return expanded
