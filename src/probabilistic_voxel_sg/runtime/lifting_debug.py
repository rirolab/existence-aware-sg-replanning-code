"""Inspectable images for the mask-to-local-voxel pipeline."""

from __future__ import annotations

import numpy as np


def _overlay_pixels(
    image_bgr: np.ndarray,
    pixels: np.ndarray,
    color_bgr: tuple[int, int, int],
    *,
    alpha: float = 0.72,
) -> np.ndarray:
    """Overlay a boolean mask or ``(u, v)`` pixel rows without altering input."""

    output = np.asarray(image_bgr).copy()
    if pixels.dtype == np.bool_:
        if pixels.shape != output.shape[:2]:
            raise ValueError("mask must align with image")
        rows, columns = np.nonzero(pixels)
    else:
        rows_data = np.asarray(pixels, dtype=np.int32)
        if rows_data.ndim != 2 or rows_data.shape[1] != 2:
            raise ValueError("pixels must have shape (N, 2)")
        columns, rows = rows_data[:, 0], rows_data[:, 1]
        valid = (
            (columns >= 0) & (columns < output.shape[1])
            & (rows >= 0) & (rows < output.shape[0])
        )
        columns, rows = columns[valid], rows[valid]
    if not len(rows):
        return output
    layer = output.copy()
    layer[rows, columns] = color_bgr
    return np.asarray(alpha * layer + (1.0 - alpha) * output, dtype=np.uint8)


def draw_lifting_pipeline_board(
    image_bgr: np.ndarray,
    *,
    object_id: str,
    label: str,
    raw_mask: np.ndarray,
    valid_depth_mask: np.ndarray,
    active_voxel_pixels_uv: np.ndarray,
    counts: dict[str, int],
    object_color_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Return a four-panel answer to "where did this object's pixels go?".

    The first two panels are model/depth inputs.  The third is the exact
    RGB-D point input sent to the local submap (identical pixels to valid
    depth by design), and the last is the active local voxel map reprojected
    into the same camera.  Therefore a discrepancy in the fourth panel is
    caused by local-map integration, not the 2-D detector or segmenter.
    """

    try:
        import cv2
    except ImportError as error:
        raise ImportError("OpenCV is required for lifting debug boards") from error
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_bgr must have shape (H, W, 3)")
    raw = np.asarray(raw_mask, dtype=np.bool_)
    valid = np.asarray(valid_depth_mask, dtype=np.bool_)
    if raw.shape != image.shape[:2] or valid.shape != image.shape[:2]:
        raise ValueError("raw_mask and valid_depth_mask must align with image")

    color_bgr = tuple(int(value) for value in object_color_rgb[::-1])
    panels = (
        ("1. MobileSAM mask", _overlay_pixels(image, raw, (0, 220, 0))),
        ("2. mask + valid depth", _overlay_pixels(image, valid, (255, 220, 0))),
        ("3. lifted RGB-D points", _overlay_pixels(image, valid, (0, 180, 255))),
        ("4. active local voxels", _overlay_pixels(image, active_voxel_pixels_uv, color_bgr)),
    )
    tile_width = min(640, image.shape[1])
    scale = tile_width / float(image.shape[1])
    tile_height = max(1, int(round(image.shape[0] * scale)))
    rendered = []
    for title, panel in panels:
        tile = cv2.resize(panel, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tile_width - 1, 24), (18, 25, 40), -1)
        cv2.putText(tile, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
        rendered.append(tile)
    board = np.vstack((np.hstack(rendered[:2]), np.hstack(rendered[2:])))
    summary = (
        f"{object_id} ({label}) | mask={counts['mask_pixels']} | "
        f"valid_depth={counts['valid_depth_pixels']} | "
        f"lifted={counts['lifted_points']} | "
        f"accepted={counts['integrated_voxels']} | "
        f"new={counts['allocated_voxels']} | active={counts['active_voxels']}"
    )
    cv2.rectangle(board, (0, board.shape[0] - 28), (board.shape[1] - 1, board.shape[0] - 1), (18, 25, 40), -1)
    cv2.putText(board, summary, (8, board.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    return board
