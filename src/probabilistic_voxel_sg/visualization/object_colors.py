"""Stable visualization colors derived from object IDs."""

from __future__ import annotations

import hashlib


# Frequently used task objects get deliberately separated colours.  Hash-only
# hues made the onion, salt shaker and tomato all land in neighbouring blues.
_LABEL_COLORS = {
    "compact_refrigerator": (56, 189, 248),  # sky blue
    "big_wooden_shelf": (148, 163, 184),     # slate gray
    "black_tabletop_gas_stove": (71, 85, 105), # dark slate
    "countertop": (203, 213, 225),            # light gray
    "silver_sink": (59, 130, 246),            # clear blue (refrigerator cyan과 구분)
    "big_aluminum_pot": (255, 179, 0),       # amber
    "green_bowl": (0, 205, 160),              # teal
    "purple_onion": (231, 75, 192),           # pink
    "small_glass_salt_shaker": (45, 172, 255),# sky blue
    "tomato_with_stem": (255, 89, 94),        # coral red
    "yellow_potato": (150, 218, 0),           # lime
}
_FALLBACK_PALETTE = (
    (255, 99, 132), (255, 159, 64), (255, 205, 86), (75, 192, 192),
    (54, 162, 235), (153, 102, 255), (201, 203, 207), (0, 205, 160),
    (231, 75, 192), (150, 218, 0), (45, 172, 255), (255, 89, 94),
)


def object_color_rgb(object_id: str) -> tuple[int, int, int]:
    """Return a stable, clearly separated RGB colour for an object ID."""

    key = str(object_id).lower()
    for label, color in _LABEL_COLORS.items():
        if key == label or key.startswith(f"{label}_"):
            return color
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return _FALLBACK_PALETTE[int.from_bytes(digest[:2], "big") % len(_FALLBACK_PALETTE)]


__all__ = ["object_color_rgb"]
