"""Resident, frame-by-frame foundation-model perception.

This package deliberately has no ROS dependency.  The model process can run
in its own CUDA environment and exchange fresh inference results with the
Humble mapping process.
"""

from .client import LivePerceptionClient, LivePerceptionObservation, LivePerceptionResult
from .masa_client import MasaTrackingClient
from .runtime import LiveInstance, LivePerceptionConfig, LivePerceptionEngine

__all__ = [
    "LiveInstance",
    "LivePerceptionClient",
    "LivePerceptionConfig",
    "LivePerceptionEngine",
    "LivePerceptionObservation",
    "LivePerceptionResult",
    "MasaTrackingClient",
]
