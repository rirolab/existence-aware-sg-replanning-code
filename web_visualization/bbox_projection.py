"""Display-only world AABB wireframes projected into a rectified RGB image."""

import numpy as np


def project_aabb(bounds, world_to_camera, camera):
    """Return clipped 2D edge segments, never a guessed 2D detector rectangle."""
    try:
        if 'corners_world' in bounds:
            corners = np.asarray(bounds['corners_world'], dtype=float)
        else:
            lo = np.asarray(bounds["min_xyz"], dtype=float)
            hi = np.asarray(bounds["max_xyz"], dtype=float)
            if lo.shape != (3,) or hi.shape != (3,) or np.any(hi < lo):
                return []
            corners = np.array([[hi[d] if i & (1 << d) else lo[d] for d in range(3)] for i in range(8)])
        transform = np.asarray(world_to_camera, dtype=float)
        fx, fy, cx, cy = (float(camera[k]) for k in ("fx", "fy", "cx", "cy"))
        width, height = float(camera["width"]), float(camera["height"])
    except (TypeError, KeyError, ValueError):
        return []
    if (corners.shape != (8, 3) or transform.shape != (4, 4)
            or not np.isfinite(np.r_[corners.ravel(), transform.ravel(), fx, fy, cx, cy, width, height]).all()
            or min(fx, fy) <= 0 or min(width, height) < 2):
        return []
    points = corners @ transform[:3, :3].T + transform[:3, 3]
    # Clip in camera space first: near plane and four image-frustum planes.
    planes = [(np.array([0, 0, 1]), -0.001),
              (np.array([fx, 0, cx]), 0), (np.array([-fx, 0, width - 1 - cx]), 0),
              (np.array([0, fy, cy]), 0), (np.array([0, -fy, height - 1 - cy]), 0)]
    segments = []
    for i in range(8):
        for bit in (1, 2, 4):
            j = i ^ bit
            if j < i:
                continue
            a, b = points[i].copy(), points[j].copy()
            visible = True
            for normal, offset in planes:
                da, db = float(normal @ a + offset), float(normal @ b + offset)
                if da < 0 and db < 0:
                    visible = False
                    break
                if (da < 0) != (db < 0):
                    intersection = a + da / (da - db) * (b - a)
                    if da < 0:
                        a = intersection
                    else:
                        b = intersection
            if visible:
                segment = [[fx*p[0]/p[2]+cx, fy*p[1]/p[2]+cy] for p in (a, b)]
                if np.isfinite(segment).all():
                    segments.append(np.clip(segment, [0, 0], [width-1, height-1]).tolist())
    return segments
