"""Raw-evidence holding belief used by the standalone PVSG runtime."""

from .config import HoldingGateConfig, load_holding_gate_config
from .candidates import (
    build_external_oak_grasp_mask_candidate,
    build_wrist_projected_contact_candidate,
)
from .evaluator import HoldingEvaluator, HoldingEvaluatorConfig
from .events import GripperMotionEventDetector, GripperMotionSample
from .gate import HoldingGate
from .joint_input import named_joint_position
from .telemetry import HoldingTelemetryWriter
from .overlay import draw_oak_gripper_evidence_overlay
from .oak_overlap import measure_grasp_overlap, measure_preocclusion_grasp_overlap
from .wrist_contact import (
    build_inner_finger_contact_bands,
    build_jaw_corridor,
    measure_jaw_corridor_overlap,
)
from .wrist_features import measure_wrist_object_geometry
from .wrist_buffer import WristRGBDBuffer
from .wrist_tf_bridge import configured_wrist_camera_tf_bridge
from .wrist_depth import align_wrist_depth_to_color

__all__ = [
    "GripperMotionEventDetector",
    "GripperMotionSample",
    "build_external_oak_grasp_mask_candidate",
    "build_wrist_projected_contact_candidate",
    "HoldingGateConfig",
    "HoldingGate",
    "named_joint_position",
    "HoldingTelemetryWriter",
    "draw_oak_gripper_evidence_overlay",
    "HoldingEvaluator",
    "HoldingEvaluatorConfig",
    "load_holding_gate_config",
    "measure_grasp_overlap",
    "measure_preocclusion_grasp_overlap",
    "build_inner_finger_contact_bands",
    "build_jaw_corridor",
    "measure_jaw_corridor_overlap",
    "measure_wrist_object_geometry",
    "WristRGBDBuffer",
    "configured_wrist_camera_tf_bridge",
    "align_wrist_depth_to_color",
]
