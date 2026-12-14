"""Sparse tuple-key index over observed global surface voxels."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .types import VoxelGridSpec, VoxelizedObject


VoxelKey = tuple[int, int, int]


@dataclass(frozen=True)
class VoxelObservationRef:
    """Reference into one object observation without copying its voxel arrays."""

    object_index: int
    voxel_offset: int


def voxel_key(index: Sequence[int]) -> VoxelKey:
    values = np.asarray(index)
    if values.shape != (3,):
        raise ValueError("voxel index must contain exactly three coordinates")
    if not np.issubdtype(values.dtype, np.integer):
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError("voxel index coordinates must be integers")
    return tuple(int(value) for value in values)


class SparseVoxelHash:
    """Hash only observed voxels; unknown coordinates remain absent."""

    def __init__(
        self,
        grid: VoxelGridSpec,
        observations: Iterable[VoxelizedObject] = (),
    ):
        self.grid = grid
        self.observations = tuple(observations)
        buckets: dict[VoxelKey, list[VoxelObservationRef]] = defaultdict(list)
        for object_index, observation in enumerate(self.observations):
            if observation.grid != grid:
                raise ValueError("all sparse-hash observations must share one voxel grid")
            for voxel_offset, index in enumerate(observation.voxel_indices):
                buckets[voxel_key(index)].append(
                    VoxelObservationRef(object_index, voxel_offset)
                )
        self._buckets = {
            key: tuple(references) for key, references in buckets.items()
        }

    def __len__(self) -> int:
        return len(self._buckets)

    def __contains__(self, index: object) -> bool:
        try:
            key = voxel_key(index)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        return key in self._buckets

    def references(self, index: Sequence[int]) -> tuple[VoxelObservationRef, ...]:
        return self._buckets.get(voxel_key(index), ())

    def keys(self) -> tuple[VoxelKey, ...]:
        return tuple(self._buckets)
