"""Raw wrist-camera geometry features for later held/not-held analysis."""

from __future__ import annotations

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics


def measure_wrist_object_geometry(
    *,
    object_position_world_m: np.ndarray,
    wrist_from_world: np.ndarray | None,
    intrinsics: CameraIntrinsics | None,
    depth_m: np.ndarray | None = None,
    fingertip_positions_world_m: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    """Measure projection, depth and fingertip distance without deciding held.

    A projected centre is only a *view-direction* measurement.  It is not a
    wrist detection and must never be interpreted as proof that the object is
    visibly segmented in the wrist image.
    """
    position = np.asarray(object_position_world_m, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("object_position_world_m must be three finite values")
    if wrist_from_world is None or intrinsics is None:
        return {"available": False, "reason": "wrist_transform_or_intrinsics_unavailable"}
    transform = np.asarray(wrist_from_world, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("wrist_from_world must be a finite 4x4 matrix")
    point = transform @ np.append(position, 1.0)
    xyz = point[:3]
    z = float(xyz[2])
    result: dict[str, object] = {
        "available": True,
        "measurement_kind": "geometric_projection_only",
        "object_in_wrist_xyz_m": xyz.tolist(),
        "forward_depth_m": z,
        "in_front_of_wrist": bool(z > 0.0),
    }
    if z <= 0.0:
        result["in_image"] = False
        return result
    u = float(intrinsics.fx * xyz[0] / z + intrinsics.cx)
    v = float(intrinsics.fy * xyz[1] / z + intrinsics.cy)
    in_image = 0.0 <= u < intrinsics.width and 0.0 <= v < intrinsics.height
    centre_distance = float(np.hypot(
        (u - intrinsics.cx) / max(1.0, intrinsics.width / 2.0),
        (v - intrinsics.cy) / max(1.0, intrinsics.height / 2.0),
    ))
    result.update({
        "projected_uv": [u, v],
        "in_image": bool(in_image),
        "view_centrality": float(np.clip(1.0 - centre_distance, 0.0, 1.0)),
    })
    if depth_m is not None and in_image:
        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.shape != (intrinsics.height, intrinsics.width):
            raise ValueError("wrist depth shape must match wrist intrinsics")
        pixel_u, pixel_v = int(round(u)), int(round(v))
        # A continuous projection can be inside while its nearest pixel is
        # outside (e.g. v=239.7 in a 240-row image). Do not invent depth there.
        pixel_valid = 0 <= pixel_u < depth.shape[1] and 0 <= pixel_v < depth.shape[0]
        observed = float(depth[pixel_v, pixel_u]) if pixel_valid else float('nan')
        valid = bool(np.isfinite(observed) and observed > 0.0)
        result["projected_depth_m"] = observed if valid else None
        result["projected_depth_valid"] = valid
        result["projected_depth_residual_m"] = abs(observed - z) if valid else None
    if fingertip_positions_world_m:
        distances = {}
        for name, tip in fingertip_positions_world_m.items():
            tip_position = np.asarray(tip, dtype=np.float64)
            if tip_position.shape == (3,) and np.isfinite(tip_position).all():
                distances[str(name)] = float(np.linalg.norm(position - tip_position))
        if distances:
            result["fingertip_distances_m"] = distances
            result["nearest_fingertip_distance_m"] = min(distances.values())
    return result
