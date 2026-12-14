"""Object-level pooling and similarity for a projected reference surface."""

from __future__ import annotations

import numpy as np


def consensus_mask(masks: np.ndarray, valid: np.ndarray, count: int) -> np.ndarray:
    masks = np.asarray(masks, dtype=np.bool_)
    valid = np.asarray(valid, dtype=np.bool_)
    if masks.ndim != 3 or valid.shape != (masks.shape[0],):
        raise ValueError("masks and valid have incompatible shapes")
    if count < 1:
        raise ValueError("count must be positive")
    indices = np.flatnonzero(valid)[:count]
    if indices.size < count:
        raise ValueError("not enough valid masks for the reference")
    result = np.mean(masks[indices], axis=0) >= 0.5
    if not np.any(result):
        raise ValueError("reference consensus mask is empty")
    return result


def pool_masked_feature(feature_map: np.ndarray, patch_weights: np.ndarray) -> np.ndarray:
    features = np.asarray(feature_map, dtype=np.float32)
    weights = np.asarray(patch_weights, dtype=np.float32)
    if features.ndim != 3 or weights.shape != features.shape[:2]:
        raise ValueError("feature map and patch weights have incompatible shapes")
    if not np.isfinite(features).all() or not np.isfinite(weights).all():
        raise ValueError("features and weights must be finite")
    weights = np.clip(weights, 0.0, 1.0)
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        raise ValueError("patch weights must contain positive support")
    pooled = np.sum(features * weights[..., None], axis=(0, 1)) / weight_sum
    norm = float(np.linalg.norm(pooled))
    if norm <= 0.0:
        raise ValueError("pooled feature has zero norm")
    return pooled / norm


def normalized_mean(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("features must be a non-empty finite matrix")
    prototype = values.mean(axis=0)
    norm = float(np.linalg.norm(prototype))
    if norm <= 0.0:
        raise ValueError("mean feature has zero norm")
    return prototype / norm


def cosine_similarities(features: np.ndarray, prototype: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    reference = np.asarray(prototype, dtype=np.float32)
    if values.ndim != 2 or reference.shape != (values.shape[1],):
        raise ValueError("features and prototype have incompatible shapes")
    if not np.isfinite(values).all() or not np.isfinite(reference).all():
        raise ValueError("features and prototype must be finite")
    return np.clip(values @ reference, -1.0, 1.0)
