"""Persistent world-aligned hash of probabilistic surface voxels."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

from .belief import VoxelBeliefState, update_semantic_belief
from .depth_evidence import DepthObservationState, update_occupancy_belief
from .spatial_hash import VoxelKey, voxel_key
from .types import VoxelGridSpec, VoxelizedObject


class PersistentGlobalVoxelMap:
    """Own the current belief state for every allocated global surface voxel."""

    def __init__(self, grid: VoxelGridSpec):
        self.grid = grid
        self._states: dict[VoxelKey, VoxelBeliefState] = {}

    @classmethod
    def from_surface_observations(
        cls,
        grid: VoxelGridSpec,
        observations: Iterable[VoxelizedObject],
        *,
        semantic_tempering: float = 0.25,
        observable_increment: float = 0.85,
    ) -> "PersistentGlobalVoxelMap":
        global_map = cls(grid)
        for observation in observations:
            global_map.integrate_surface_observation(
                observation,
                semantic_tempering=semantic_tempering,
                observable_increment=observable_increment,
            )
        return global_map

    @classmethod
    def from_states(
        cls,
        grid: VoxelGridSpec,
        states: Iterable[tuple[Sequence[int], VoxelBeliefState]],
    ) -> "PersistentGlobalVoxelMap":
        global_map = cls(grid)
        for index, state in states:
            key = voxel_key(index)
            if key in global_map._states:
                raise ValueError("global voxel state keys must be unique")
            if not isinstance(state, VoxelBeliefState):
                raise TypeError("global voxel values must be VoxelBeliefState instances")
            global_map._states[key] = state
        return global_map

    def __len__(self) -> int:
        return len(self._states)

    def __contains__(self, index: object) -> bool:
        try:
            key = voxel_key(index)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        return key in self._states

    def keys(self) -> tuple[VoxelKey, ...]:
        return tuple(self._states)

    def items(self) -> Iterator[tuple[VoxelKey, VoxelBeliefState]]:
        return iter(self._states.items())

    def state(self, index: object) -> VoxelBeliefState:
        return self._states[voxel_key(index)]  # type: ignore[arg-type]

    def integrate_surface_observation(
        self,
        observation: VoxelizedObject,
        *,
        semantic_tempering: float = 0.25,
        observable_increment: float = 0.85,
    ) -> None:
        if observation.grid != self.grid:
            raise ValueError("surface observation must use the global map grid")
        for index in observation.voxel_indices:
            key = voxel_key(index)
            prior = self._states.get(key, VoxelBeliefState())
            geometry_posterior = update_occupancy_belief(
                prior,
                DepthObservationState.OBSERVABLE,
                frame_id=observation.frame_id,
                observable_increment=observable_increment,
            )
            semantic_posterior = update_semantic_belief(
                geometry_posterior.semantics,
                observation.detection.label,
                observation.detection.score,
                tempering=semantic_tempering,
            )
            self._states[key] = VoxelBeliefState(
                occupancy_log_odds=geometry_posterior.occupancy_log_odds,
                semantics=semantic_posterior,
                observation_count=geometry_posterior.observation_count,
                last_observed_frame=geometry_posterior.last_observed_frame,
            )
