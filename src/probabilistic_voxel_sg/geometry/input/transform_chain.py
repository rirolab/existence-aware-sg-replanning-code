"""Small transform graph used to avoid buffering unrelated robot TF frames."""

from __future__ import annotations

from collections import deque
from typing import Mapping

import numpy as np


TransformEdge = tuple[str, str]


def resolve_transform_chain(
    transforms: Mapping[TransformEdge, np.ndarray],
    *,
    target_frame: str,
    source_frame: str,
) -> np.ndarray | None:
    """Return ``target_T_source`` from a sparse graph of ``parent_T_child``."""

    target = str(target_frame).strip()
    source = str(source_frame).strip()
    if not target or not source:
        raise ValueError("target_frame and source_frame must be non-empty")
    if target == source:
        return np.eye(4, dtype=np.float64)
    adjacency: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (parent, child), matrix in transforms.items():
        transform = np.asarray(matrix, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("transform matrices must be finite 4x4 arrays")
        adjacency.setdefault(parent, []).append((child, transform))
        adjacency.setdefault(child, []).append((parent, np.linalg.inv(transform)))
    queue = deque([(target, np.eye(4, dtype=np.float64))])
    visited = {target}
    while queue:
        frame, target_from_frame = queue.popleft()
        for neighbor, frame_from_neighbor in adjacency.get(frame, []):
            if neighbor in visited:
                continue
            target_from_neighbor = target_from_frame @ frame_from_neighbor
            if neighbor == source:
                return target_from_neighbor
            visited.add(neighbor)
            queue.append((neighbor, target_from_neighbor))
    return None
