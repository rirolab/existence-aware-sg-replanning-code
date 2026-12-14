"""File-backed confidence policy for GroundingDINO detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GroundingDinoThresholds:
    """Confidence policy used to produce 2D *candidates*, not object IDs."""

    box_threshold: float
    text_threshold: float
    nms_iou: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


def default_detection_config_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "perception" / "detection.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "configs/perception/detection.yaml was not found; pass --detector-config"
    )


def load_grounding_dino_thresholds(path: str | Path | None = None) -> GroundingDinoThresholds:
    """Read the shared YAML policy and reject missing or malformed fields."""

    config_path = default_detection_config_path() if path is None else Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"GroundingDINO config not found: {config_path}")
    try:
        import yaml
    except ImportError as error:
        raise ImportError("PyYAML is required to read configs/perception/detection.yaml") from error
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("grounding_dino"), dict):
        raise ValueError("detection config must contain a grounding_dino mapping")
    values = payload["grounding_dino"]
    try:
        return GroundingDinoThresholds(
            box_threshold=float(values["box_threshold"]),
            text_threshold=float(values["text_threshold"]),
            nms_iou=float(values["nms_iou"]),
        )
    except KeyError as error:
        raise ValueError(f"detection config is missing {error.args[0]}") from error
