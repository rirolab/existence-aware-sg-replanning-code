"""RViz wireframes for scene-graph object AABBs."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from probabilistic_voxel_sg.scene_graph import WorldAABB
from .object_colors import object_color_rgb


_EDGES = (
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
)


def aabb_wireframe_points(aabb: WorldAABB) -> np.ndarray:
    """Return 24 world points forming the twelve AABB line segments."""

    if not isinstance(aabb, WorldAABB):
        raise TypeError("aabb must be a WorldAABB")
    corners = aabb.corners_world
    return np.asarray([corners[index] for edge in _EDGES for index in edge])


def create_aabb_marker_array(
    aabbs: Iterable[WorldAABB], *, frame_id: str, stamp: Any
) -> Any:
    """Create a replace-all RViz marker array for the current active objects."""

    try:
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import Marker, MarkerArray
    except ImportError as error:
        raise ImportError("ROS visualization_msgs and geometry_msgs are required") from error
    markers = [Marker()]
    markers[0].action = Marker.DELETEALL
    markers[0].header.frame_id = str(frame_id)
    markers[0].header.stamp = stamp
    for marker_id, aabb in enumerate(sorted(aabbs, key=lambda item: item.object_id)):
        marker = Marker()
        marker.header.frame_id = str(frame_id)
        marker.header.stamp = stamp
        marker.ns = "pvsg_object_aabb"
        marker.id = marker_id
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.008
        red, green, blue = object_color_rgb(aabb.object_id)
        marker.color.r, marker.color.g, marker.color.b = red / 255.0, green / 255.0, blue / 255.0
        marker.color.a = 0.95
        marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in aabb_wireframe_points(aabb)]
        markers.append(marker)
    return MarkerArray(markers=markers)
