"""Human-review overlay for raw external-OAK gripper evidence."""

from __future__ import annotations

import cv2
import numpy as np


def draw_oak_gripper_evidence_overlay(image_bgr, gripper_mask, candidates):
    """Draw gripper silhouette, object contours, intersections and ratios."""
    image = np.asarray(image_bgr, dtype=np.uint8).copy()
    gripper = np.asarray(gripper_mask, dtype=bool)
    if image.ndim != 3 or image.shape[:2] != gripper.shape:
        raise ValueError("image and gripper mask must have matching image shape")
    image[gripper] = (
        0.40 * image[gripper] + 0.60 * np.asarray((0, 255, 255), dtype=np.float32)
    ).astype(np.uint8)
    for candidate in candidates or ():
        mask = np.asarray(candidate["mask"], dtype=bool)
        if mask.shape != gripper.shape:
            raise ValueError("candidate mask must match gripper mask")
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (255, 255, 0), 2)
        intersection = mask & gripper
        image[intersection] = (
            0.20 * image[intersection] + 0.80 * np.asarray((0, 0, 255), dtype=np.float32)
        ).astype(np.uint8)
        x0, y0, _, _ = [int(round(value)) for value in candidate["bbox_xyxy"]]
        text = f"{candidate['label']} grip={float(candidate['overlap_ratio']):.2f}"
        cv2.putText(image, text, (max(0, x0), max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (max(0, x0), max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return image
