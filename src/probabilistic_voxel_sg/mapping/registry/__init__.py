"""Live movable-object identity, registration and existence belief."""

from .config import ConfiguredObject, SceneObjectConfig, load_scene_object_config
from .association import AssociationMeasurement
from .registry import ObjectRecord, ObjectRegistry
from .registration import (
    CandidateRegistrationConfig,
    CandidateSnapshot,
    MovableObjectCandidateRegistrar,
    MovableObjectObservation,
    ReassociationSnapshot,
    RegisteredMovableObject,
    RegistrationUpdate,
    load_candidate_registration_config,
)
__all__ = [
    "ConfiguredObject",
    "ObjectRecord",
    "ObjectRegistry",
    "CandidateRegistrationConfig",
    "AssociationMeasurement",
    "CandidateSnapshot",
    "MovableObjectCandidateRegistrar",
    "MovableObjectObservation",
    "ReassociationSnapshot",
    "RegisteredMovableObject",
    "RegistrationUpdate",
    "SceneObjectConfig",
    "load_scene_object_config",
    "load_candidate_registration_config",
]
