"""Lossless one-bit binary mask transport, with legacy PNG decoding."""

import base64
import numpy as np


def encode_packed_mask(mask: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=np.bool_)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    return {
        "encoding": "packbits-v1",
        "shape": list(mask.shape),
        "data": base64.b64encode(np.packbits(mask, axis=None).tobytes()).decode("ascii"),
    }


def decode_mask(value, expected_shape=None) -> np.ndarray:
    if isinstance(value, dict):
        if value.get("encoding") != "packbits-v1":
            raise ValueError("unsupported mask encoding")
        shape = value.get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or any(
            type(n) is not int or n < 0 for n in shape
        ):
            raise ValueError("invalid mask shape")
        if expected_shape is not None and tuple(shape) != tuple(expected_shape):
            raise ValueError("mask shape does not match image")
        count = shape[0] * shape[1]
        packed = base64.b64decode(value["data"], validate=True)
        if len(packed) != (count + 7) // 8:
            raise ValueError("packed mask byte count does not match shape")
        mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[:count]
        return mask.reshape(shape).astype(np.bool_)
    import cv2
    packed = base64.b64decode(str(value).encode("ascii"), validate=True)
    mask = cv2.imdecode(np.frombuffer(packed, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("unreadable PNG mask")
    if expected_shape is not None and mask.shape != tuple(expected_shape):
        raise ValueError("mask shape does not match image")
    return mask > 0
