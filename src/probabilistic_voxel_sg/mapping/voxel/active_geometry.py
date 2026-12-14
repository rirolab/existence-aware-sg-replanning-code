"""Block-hashed vectorized storage for the high-rate active geometry map."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .spatial_hash import VoxelKey
from .types import VoxelGridSpec


@dataclass(frozen=True)
class ActiveGeometrySnapshot:
    """Immutable index-aligned state exported from all active blocks."""

    voxel_indices: np.ndarray
    occupancy_log_odds: np.ndarray
    observation_counts: np.ndarray
    last_observed_sequences: np.ndarray
    disappearance_streaks: np.ndarray

    def __post_init__(self) -> None:
        indices = np.array(self.voxel_indices, dtype=np.int64, copy=True)
        occupancy = np.array(self.occupancy_log_odds, dtype=np.float32, copy=True)
        counts = np.array(self.observation_counts, dtype=np.uint32, copy=True)
        sequences = np.array(self.last_observed_sequences, dtype=np.int64, copy=True)
        streaks = np.array(self.disappearance_streaks, dtype=np.uint8, copy=True)
        if indices.ndim != 2 or indices.shape[1:] != (3,):
            raise ValueError("snapshot voxel_indices must have shape (N, 3)")
        voxel_count = indices.shape[0]
        if any(
            values.shape != (voxel_count,)
            for values in (occupancy, counts, sequences, streaks)
        ):
            raise ValueError("snapshot state arrays must be voxel-aligned")
        for values in (indices, occupancy, counts, sequences, streaks):
            values.setflags(write=False)
        object.__setattr__(self, "voxel_indices", indices)
        object.__setattr__(self, "occupancy_log_odds", occupancy)
        object.__setattr__(self, "observation_counts", counts)
        object.__setattr__(self, "last_observed_sequences", sequences)
        object.__setattr__(self, "disappearance_streaks", streaks)


@dataclass
class ActiveGeometryBlock:
    """Sparse arrays for allocated voxels inside one fixed-size block."""

    block_size: int
    local_codes: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.uint16)
    )
    occupancy_log_odds: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float32)
    )
    observation_counts: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.uint32)
    )
    last_observed_sequences: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.int64)
    )
    disappearance_streaks: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.uint8)
    )

    def __post_init__(self) -> None:
        if self.block_size <= 0 or self.block_size**3 > np.iinfo(np.uint16).max:
            raise ValueError("block_size cubed must fit in uint16")
        count = self.local_codes.shape[0]
        if self.local_codes.shape != (count,) or any(
            values.shape != (count,)
            for values in (
                self.occupancy_log_odds,
                self.observation_counts,
                self.last_observed_sequences,
                self.disappearance_streaks,
            )
        ):
            raise ValueError("active block state arrays must be one-dimensional and aligned")

    def integrate_observed(
        self,
        local_codes: np.ndarray,
        *,
        sequence_id: int,
        log_odds_increment: float,
        maximum_log_odds: float,
        new_voxel_prior_log_odds: float = 0.0,
    ) -> None:
        incoming = np.unique(np.asarray(local_codes, dtype=np.uint16))
        if incoming.size == 0:
            return
        if int(incoming[-1]) >= self.block_size**3:
            raise ValueError("local voxel code is outside the block")
        if self.local_codes.size:
            observed_positions = np.searchsorted(self.local_codes, incoming)
            positions_in_range = observed_positions < self.local_codes.size
            already_allocated = np.zeros(incoming.size, dtype=bool)
            already_allocated[positions_in_range] = (
                self.local_codes[observed_positions[positions_in_range]]
                == incoming[positions_in_range]
            )
            if already_allocated.all():
                self.occupancy_log_odds[observed_positions] = np.minimum(
                    self.occupancy_log_odds[observed_positions] + log_odds_increment,
                    maximum_log_odds,
                )
                self.observation_counts[observed_positions] += 1
                self.last_observed_sequences[observed_positions] = sequence_id
                return
        merged = np.union1d(self.local_codes, incoming).astype(np.uint16, copy=False)
        merged_occupancy = np.full(
            merged.size, new_voxel_prior_log_odds, dtype=np.float32
        )
        merged_counts = np.zeros(merged.size, dtype=np.uint32)
        merged_last = np.full(merged.size, -1, dtype=np.int64)
        merged_streaks = np.zeros(merged.size, dtype=np.uint8)
        if self.local_codes.size:
            old_positions = np.searchsorted(merged, self.local_codes)
            merged_occupancy[old_positions] = self.occupancy_log_odds
            merged_counts[old_positions] = self.observation_counts
            merged_last[old_positions] = self.last_observed_sequences
            merged_streaks[old_positions] = self.disappearance_streaks
        observed_positions = np.searchsorted(merged, incoming)
        merged_occupancy[observed_positions] = np.minimum(
            merged_occupancy[observed_positions] + log_odds_increment,
            maximum_log_odds,
        )
        merged_counts[observed_positions] += 1
        merged_last[observed_positions] = sequence_id
        self.local_codes = merged
        self.occupancy_log_odds = merged_occupancy
        self.observation_counts = merged_counts
        self.last_observed_sequences = merged_last
        self.disappearance_streaks = merged_streaks


class BlockHashedActiveGeometryMap:
    """Update only touched blocks while keeping voxel state in compact arrays."""

    def __init__(
        self,
        grid: VoxelGridSpec = VoxelGridSpec(voxel_size_m=0.01),
        *,
        block_size: int = 16,
    ):
        if block_size <= 0 or block_size**3 > np.iinfo(np.uint16).max:
            raise ValueError("block_size cubed must fit in uint16")
        self.grid = grid
        self.block_size = int(block_size)
        self._blocks: dict[VoxelKey, ActiveGeometryBlock] = {}

    @classmethod
    def from_snapshot(
        cls,
        grid: VoxelGridSpec,
        snapshot: ActiveGeometrySnapshot,
        *,
        block_size: int = 16,
    ) -> "BlockHashedActiveGeometryMap":
        """Restore compact hashed blocks without changing posterior state."""

        active_map = cls(grid, block_size=block_size)
        indices = snapshot.voxel_indices
        if indices.shape[0] == 0:
            return active_map
        if np.unique(indices, axis=0).shape[0] != indices.shape[0]:
            raise ValueError("snapshot voxel indices must be unique")
        block_indices = np.floor_divide(indices, active_map.block_size)
        local = indices - block_indices * active_map.block_size
        local_codes = (
            local[:, 0]
            + active_map.block_size
            * (local[:, 1] + active_map.block_size * local[:, 2])
        ).astype(np.uint16)
        order = np.lexsort(
            (
                local_codes,
                block_indices[:, 2],
                block_indices[:, 1],
                block_indices[:, 0],
            )
        )
        sorted_blocks = block_indices[order]
        boundaries = (
            np.flatnonzero(np.any(np.diff(sorted_blocks, axis=0) != 0, axis=1)) + 1
        )
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [indices.shape[0]]))
        for start, end in zip(starts, ends):
            positions = order[start:end]
            key = tuple(int(value) for value in sorted_blocks[start])
            active_map._blocks[key] = ActiveGeometryBlock(
                active_map.block_size,
                local_codes=local_codes[positions].copy(),
                occupancy_log_odds=snapshot.occupancy_log_odds[positions].copy(),
                observation_counts=snapshot.observation_counts[positions].copy(),
                last_observed_sequences=(
                    snapshot.last_observed_sequences[positions].copy()
                ),
                disappearance_streaks=(
                    snapshot.disappearance_streaks[positions].copy()
                ),
            )
        return active_map

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    @property
    def allocated_voxel_count(self) -> int:
        return sum(block.local_codes.size for block in self._blocks.values())

    def block(self, block_key: VoxelKey) -> ActiveGeometryBlock:
        return self._blocks[tuple(int(value) for value in block_key)]

    def integrate_voxel_indices(
        self,
        voxel_indices: np.ndarray,
        *,
        sequence_id: int,
        log_odds_increment: float = 0.85,
        maximum_log_odds: float = 10.0,
    ) -> None:
        indices = np.asarray(voxel_indices)
        if indices.ndim != 2 or indices.shape[1:] != (3,):
            raise ValueError("voxel_indices must have shape (N, 3)")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("voxel_indices must contain integers")
        if not np.isfinite(log_odds_increment) or log_odds_increment <= 0.0:
            raise ValueError("log_odds_increment must be positive and finite")
        if not np.isfinite(maximum_log_odds) or maximum_log_odds <= 0.0:
            raise ValueError("maximum_log_odds must be positive and finite")
        sequence_id = int(sequence_id)
        if sequence_id < 0:
            raise ValueError("sequence_id must be non-negative")
        if indices.shape[0] == 0:
            return

        indices = indices.astype(np.int64, copy=False)
        block_indices = np.floor_divide(indices, self.block_size)
        local_indices = indices - block_indices * self.block_size
        local_codes = (
            local_indices[:, 0]
            + self.block_size
            * (local_indices[:, 1] + self.block_size * local_indices[:, 2])
        ).astype(np.uint16)
        order = np.lexsort(
            (block_indices[:, 2], block_indices[:, 1], block_indices[:, 0])
        )
        sorted_blocks = block_indices[order]
        boundaries = (
            np.flatnonzero(np.any(np.diff(sorted_blocks, axis=0) != 0, axis=1)) + 1
        )
        starts = np.concatenate(([0], boundaries))
        unique_blocks = sorted_blocks[starts]
        code_groups = np.split(local_codes[order], boundaries)
        for block_index, codes in zip(unique_blocks, code_groups):
            key = tuple(int(value) for value in block_index)
            block = self._blocks.get(key)
            if block is None:
                block = ActiveGeometryBlock(self.block_size)
                self._blocks[key] = block
            block.integrate_observed(
                codes,
                sequence_id=sequence_id,
                log_odds_increment=float(log_odds_increment),
                maximum_log_odds=float(maximum_log_odds),
            )

    def integrate_new_voxel_indices(
        self,
        voxel_indices: np.ndarray,
        *,
        sequence_id: int,
        prior_log_odds: float = 0.0,
        surface_log_odds_increment: float = 0.85,
        maximum_log_odds: float = 10.0,
    ) -> int:
        """Allocate newly observed surface voxels without rewarding old voxels twice."""

        indices = np.asarray(voxel_indices)
        if indices.ndim != 2 or indices.shape[1:] != (3,):
            raise ValueError("voxel_indices must have shape (N, 3)")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("voxel_indices must contain integers")
        sequence_id = int(sequence_id)
        prior_log_odds = float(prior_log_odds)
        surface_log_odds_increment = float(surface_log_odds_increment)
        maximum_log_odds = float(maximum_log_odds)
        if sequence_id < 0:
            raise ValueError("sequence_id must be non-negative")
        if not np.isfinite(prior_log_odds):
            raise ValueError("prior_log_odds must be finite")
        if (
            not np.isfinite(surface_log_odds_increment)
            or surface_log_odds_increment <= 0.0
        ):
            raise ValueError("surface_log_odds_increment must be positive and finite")
        if not np.isfinite(maximum_log_odds) or maximum_log_odds <= 0.0:
            raise ValueError("maximum_log_odds must be positive and finite")
        if abs(prior_log_odds) > maximum_log_odds:
            raise ValueError("prior_log_odds must be within log-odds bounds")
        if indices.shape[0] == 0:
            return 0

        indices = indices.astype(np.int64, copy=False)
        block_indices = np.floor_divide(indices, self.block_size)
        local_indices = indices - block_indices * self.block_size
        local_codes = (
            local_indices[:, 0]
            + self.block_size
            * (local_indices[:, 1] + self.block_size * local_indices[:, 2])
        ).astype(np.uint16)
        order = np.lexsort(
            (block_indices[:, 2], block_indices[:, 1], block_indices[:, 0])
        )
        sorted_blocks = block_indices[order]
        boundaries = (
            np.flatnonzero(np.any(np.diff(sorted_blocks, axis=0) != 0, axis=1)) + 1
        )
        starts = np.concatenate(([0], boundaries))
        unique_blocks = sorted_blocks[starts]
        code_groups = np.split(local_codes[order], boundaries)
        allocated = 0
        for block_index, codes in zip(unique_blocks, code_groups):
            key = tuple(int(value) for value in block_index)
            block = self._blocks.get(key)
            incoming = np.unique(codes)
            if block is None:
                block = ActiveGeometryBlock(self.block_size)
                self._blocks[key] = block
                new_codes = incoming
            else:
                positions = np.searchsorted(block.local_codes, incoming)
                positions_in_range = positions < block.local_codes.size
                already_allocated = np.zeros(incoming.size, dtype=bool)
                already_allocated[positions_in_range] = (
                    block.local_codes[positions[positions_in_range]]
                    == incoming[positions_in_range]
                )
                new_codes = incoming[~already_allocated]
            if new_codes.size == 0:
                continue
            block.integrate_observed(
                new_codes,
                sequence_id=sequence_id,
                log_odds_increment=surface_log_odds_increment,
                maximum_log_odds=maximum_log_odds,
                new_voxel_prior_log_odds=prior_log_odds,
            )
            allocated += int(new_codes.size)
        return allocated

    def snapshot(self) -> ActiveGeometrySnapshot:
        index_chunks = []
        occupancy_chunks = []
        count_chunks = []
        sequence_chunks = []
        streak_chunks = []
        for key in sorted(self._blocks):
            block = self._blocks[key]
            codes = block.local_codes.astype(np.int64)
            local_x = codes % self.block_size
            local_y = (codes // self.block_size) % self.block_size
            local_z = codes // (self.block_size**2)
            local = np.column_stack((local_x, local_y, local_z))
            index_chunks.append(
                np.asarray(key, dtype=np.int64) * self.block_size + local
            )
            occupancy_chunks.append(block.occupancy_log_odds)
            count_chunks.append(block.observation_counts)
            sequence_chunks.append(block.last_observed_sequences)
            streak_chunks.append(block.disappearance_streaks)
        if not index_chunks:
            return ActiveGeometrySnapshot(
                voxel_indices=np.empty((0, 3), dtype=np.int64),
                occupancy_log_odds=np.empty((0,), dtype=np.float32),
                observation_counts=np.empty((0,), dtype=np.uint32),
                last_observed_sequences=np.empty((0,), dtype=np.int64),
                disappearance_streaks=np.empty((0,), dtype=np.uint8),
            )
        return ActiveGeometrySnapshot(
            voxel_indices=np.concatenate(index_chunks, axis=0),
            occupancy_log_odds=np.concatenate(occupancy_chunks),
            observation_counts=np.concatenate(count_chunks),
            last_observed_sequences=np.concatenate(sequence_chunks),
            disappearance_streaks=np.concatenate(streak_chunks),
        )

    def voxel_indices(self) -> np.ndarray:
        return self.snapshot().voxel_indices
