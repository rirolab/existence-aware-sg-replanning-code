"""Current-observation jaw overlap, kept separate from saved map poses."""
import numpy as np
import cv2
from scipy.spatial import cKDTree


def measure_map_projection(points_world, context):
    """Stored geometry is candidate evidence only, never current motion."""
    if context is None or points_world is None or not len(points_world):
        return {'available':False}
    transform=context.get('wrist_from_world')
    if transform is None or context.get('jaw_corridor') is None:
        return {'available':False}
    points=np.asarray(points_world)
    xyz=points@transform[:3,:3].T+transform[:3,3]
    xyz=xyz[np.isfinite(xyz).all(axis=1)&(xyz[:,2]>.01)]
    intr=context['intrinsics']
    mask=np.zeros((intr.height,intr.width),np.uint8)
    if len(xyz):
        uv=np.floor(np.column_stack((intr.fx*xyz[:,0]/xyz[:,2]+intr.cx,
                                     intr.fy*xyz[:,1]/xyz[:,2]+intr.cy))).astype(int)
        uv=uv[(uv[:,0]>=0)&(uv[:,0]<intr.width)&(uv[:,1]>=0)&(uv[:,1]<intr.height)]
        mask[uv[:,1],uv[:,0]]=1
    mask=cv2.dilate(mask,np.ones((3,3),np.uint8)).astype(bool)
    n=int(mask.sum())
    jaw=context['jaw_corridor']
    fingers=context.get('finger_mask',np.zeros_like(mask))
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    jaw_overlap_pixels = int((mask & jaw).sum())
    finger_overlap_pixels = int((mask & fingers).sum())
    return dict(available=bool(n),source='stored_map_candidate_only',projected_pixels=n,
        jaw_overlap_pixels=jaw_overlap_pixels,
        finger_overlap_pixels=finger_overlap_pixels,
        jaw_overlap_ratio=float(jaw_overlap_pixels/max(n,1)),
        finger_overlap_ratio=float(finger_overlap_pixels/max(n,1)),
        polygons_uv=[cv2.approxPolyDP(c,1,True).reshape(-1,2).tolist() for c in contours],
        jaw_polygon_uv=context.get('jaw_polygon_uv',[]))


def inner_surface_tree(left, right):
    """Approximate inward-facing halves of URDF surface samples, not contact force."""
    left, right = np.asarray(left), np.asarray(right)
    if not len(left) or not len(right):
        return None
    lc, rc = np.mean(left, axis=0), np.mean(right, axis=0)
    direction = rc-lc
    if np.linalg.norm(direction) < 1e-6:
        return None
    inward = np.concatenate((left[(left-lc) @ direction >= 0],
                             right[(right-rc) @ direction <= 0]))
    return cKDTree(inward) if len(inward) else None


def measure_grasp_geometry(points_world, context):
    if context is None or points_world is None or not len(points_world):
        return {"available": False}
    corridor = context.get("jaw_corridor")
    transform = context.get("wrist_from_world")
    if corridor is None or transform is None or not np.any(corridor):
        return {"available": False}
    points = np.asarray(points_world, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return {"available": False}
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    intr = context["intrinsics"]
    front = xyz[:, 2] > .01
    visible = xyz[front]
    uv = np.column_stack((intr.fx * visible[:, 0] / visible[:, 2] + intr.cx,
                          intr.fy * visible[:, 1] / visible[:, 2] + intr.cy))
    pixels = np.floor(uv).astype(int)
    inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < intr.width)
              & (pixels[:, 1] >= 0) & (pixels[:, 1] < intr.height))
    pixels = pixels[inside]
    in_jaw = corridor[pixels[:, 1], pixels[:, 0]]
    # Denominator includes off-screen points, avoiding tiny visible slivers
    # appearing to provide full support.
    ratio = float(np.count_nonzero(in_jaw) / len(points))
    camera_world = np.linalg.inv(transform)[:3, 3]
    tree = context.get("inner_surface_tree")
    surface_distance = None
    if tree is not None:
        distances, _ = tree.query(xyz)
        # Robust near-surface support, not a single accidental closest point.
        surface_distance = float(np.percentile(distances, 5))
    return {"available": True, "source": "current_oak_depth_cloud",
            "inner_finger_surface_distance_m": surface_distance,
            "surface_distance_kind": "urdf_inward_half_samples_p05",
            "jaw_polygon_uv": context.get("jaw_polygon_uv", []),
            "projected_center_uv": (np.median(uv, axis=0).tolist() if len(uv) else None),
            "jaw_overlap_ratio": ratio, "jaw_point_count": int(in_jaw.sum()),
            "point_count": len(points), "object_world_m": np.median(points, axis=0).tolist(),
            "object_wrist_m": np.median(xyz, axis=0).tolist(),
            "wrist_world_m": camera_world.tolist()}
