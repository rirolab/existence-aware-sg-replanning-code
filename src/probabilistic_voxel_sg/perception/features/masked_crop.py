"""Object-centred RGB crops for comparable DINO appearance features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MaskedContextCrop:
    """RGB crop and its local object mask.

    ``xyxy`` is in the source image.  The crop deliberately retains a small
    ring around the object: DINO needs natural context, while the local mask
    still prevents that ring from being averaged into the object feature.
    """

    rgb: np.ndarray
    mask: np.ndarray
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class DinoAppearanceConfig:
    """Explicit policy for the context retained around a masked object."""

    context_fraction: float

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.context_fraction) <= 1.0:
            raise ValueError("context_fraction must be in [0, 1]")


def default_dino_appearance_config_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "perception" / "dinov3_appearance.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "configs/perception/dinov3_appearance.yaml was not found; pass an appearance config"
    )


def load_dino_appearance_config(path: str | Path | None = None) -> DinoAppearanceConfig:
    config_path = default_dino_appearance_config_path() if path is None else Path(path)
    try:
        import yaml
    except ImportError as error:
        raise ImportError("PyYAML is required to read DINO appearance config") from error
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("dinov3_appearance"), dict):
        raise ValueError("DINO appearance config must contain a dinov3_appearance mapping")
    try:
        return DinoAppearanceConfig(
            context_fraction=float(payload["dinov3_appearance"]["context_fraction"])
        )
    except KeyError as error:
        raise ValueError(f"DINO appearance config is missing {error.args[0]}") from error


def masked_context_crop(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    context_fraction: float = 0.25,
) -> MaskedContextCrop | None:
    """Return an object-centred crop with a proportional context border.

    The same operation is applied to a detected MobileSAM mask and to the
    projected mask of a missing object.  Therefore cosine similarity compares
    two object-centred views, rather than two patches of the full kitchen.
    """

    image = np.asarray(image_rgb)
    local_mask = np.asarray(mask, dtype=np.bool_)
    if image.ndim != 3 or image.shape[2] != 3 or local_mask.shape != image.shape[:2]:
        raise ValueError("image_rgb and mask must have matching HxW dimensions")
    if not 0.0 <= float(context_fraction) <= 1.0:
        raise ValueError("context_fraction must be in [0, 1]")
    ys, xs = np.nonzero(local_mask)
    if len(xs) == 0:
        return None
    height, width = local_mask.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad_x = max(1, int(round((x1 - x0) * float(context_fraction))))
    pad_y = max(1, int(round((y1 - y0) * float(context_fraction))))
    x0, x1 = max(0, x0 - pad_x), min(width, x1 + pad_x)
    y0, y1 = max(0, y0 - pad_y), min(height, y1 + pad_y)
    return MaskedContextCrop(
        rgb=np.ascontiguousarray(image[y0:y1, x0:x1]),
        mask=np.ascontiguousarray(local_mask[y0:y1, x0:x1]),
        xyxy=(x0, y0, x1, y1),
    )
