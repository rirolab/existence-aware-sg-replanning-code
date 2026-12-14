"""Known wrist-camera TF bridge shared with the earlier holding stack."""

from __future__ import annotations

import numpy as np


def configured_wrist_camera_tf_bridge(
    wrist_input: dict[str, object],
) -> tuple[tuple[str, str], np.ndarray] | None:
    """Return the explicitly calibrated URDF-to-driver identity bridge.

    The earlier stack launched ``static_transform_publisher 0 0 0 0 0 0`` for
    this edge.  Keeping it config-gated prevents silently inventing a camera
    extrinsic on another robot or calibration.
    """
    if not bool(wrist_input.get("identity_urdf_to_driver_link", False)):
        return None
    urdf_link = str(wrist_input.get("urdf_camera_link", "")).strip()
    driver_link = str(wrist_input.get("driver_camera_link", "")).strip()
    if not urdf_link or not driver_link:
        raise ValueError("wrist TF bridge requires urdf_camera_link and driver_camera_link")
    return (urdf_link, driver_link), np.eye(4, dtype=np.float64)
