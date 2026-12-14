"""Human-readable overlay for projected local-map depth checks."""

from __future__ import annotations

import numpy as np

from probabilistic_voxel_sg.mapping.occupancy import depth_observation_probabilities


def draw_projected_depth_overlay(
    image_bgr: np.ndarray,
    *,
    label: str,
    color_rgb: tuple[int, int, int],
    pixels_uv: np.ndarray,
    projected_depth_m: np.ndarray,
    measured_depth_m: np.ndarray,
    residual_m: np.ndarray,
    depth_standard_deviation_m: float = 0.03,
) -> np.ndarray:
    """Draw saved-voxel rays and their current depth comparison.

    Object colour means an expected saved surface; red means that this ray now
    reads a closer foreground surface (occlusion); yellow means a farther
    surface (empty-space/deletion evidence).  The label reports median
    expected and measured depth, so an RGB image and status JSON explain the
    same decision.
    """

    try:
        import cv2
    except ImportError as error:
        raise ImportError("OpenCV is required for projection debug overlays") from error
    output = np.asarray(image_bgr).copy()
    pixels = np.asarray(pixels_uv, dtype=np.int32)
    projected = np.asarray(projected_depth_m, dtype=np.float32)
    measured = np.asarray(measured_depth_m, dtype=np.float32)
    residual = np.asarray(residual_m, dtype=np.float32)
    if output.ndim != 3 or output.shape[2] != 3 or pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("invalid projection debug input shapes")
    height, width = output.shape[:2]
    in_image = (
        (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        & np.isfinite(projected) & np.isfinite(measured) & np.isfinite(residual)
    )
    if not np.any(in_image):
        return output
    pixels = pixels[in_image]
    projected = projected[in_image]
    measured = measured[in_image]
    residual = residual[in_image]
    likelihood = depth_observation_probabilities(residual, depth_standard_deviation_m)
    layer = output.copy()
    base_bgr = tuple(int(value) for value in color_rgb[::-1])
    layer[pixels[:, 1], pixels[:, 0]] = base_bgr
    # The most likely category wins; this makes the reason visible without a
    # hidden hard threshold.
    occluded = likelihood.occluded > np.maximum(likelihood.surface, likelihood.empty)
    empty = likelihood.empty > np.maximum(likelihood.surface, likelihood.occluded)
    layer[pixels[occluded, 1], pixels[occluded, 0]] = (0, 0, 255)
    layer[pixels[empty, 1], pixels[empty, 0]] = (0, 255, 255)
    output = cv2.addWeighted(layer, 0.72, output, 0.28, 0.0)
    x0, y0 = int(pixels[:, 0].min()), int(pixels[:, 1].min())
    z_ref, z_obs = float(np.median(projected)), float(np.median(measured))
    occlusion = float(np.mean(likelihood.occluded))
    text = f"{label}: O={occlusion:.2f} z={z_ref:.2f}->{z_obs:.2f}m"
    cv2.putText(
        output, text, (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
        0.42, base_bgr, 1, cv2.LINE_AA,
    )
    return output
