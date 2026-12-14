"""Local-checkpoint DINOv3 dense patch features through timm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DinoV3TimmConfig:
    checkpoint: Path
    model_name: str = "vit_small_patch16_dinov3_qkvb"
    input_width: int = 640
    input_height: int = 352
    device: str = "cuda"
    use_amp: bool = True

    def validate(self, *, require_checkpoint: bool = True) -> None:
        width = int(self.input_width)
        height = int(self.input_height)
        if require_checkpoint and not Path(self.checkpoint).expanduser().is_file():
            raise FileNotFoundError(f"DINOv3 checkpoint not found: {self.checkpoint}")
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError("DINOv3 input width and height must be positive multiples of 16")
        if not str(self.model_name).strip() or not str(self.device).strip():
            raise ValueError("model_name and device must be non-empty")


@dataclass(frozen=True)
class DenseFeatureResult:
    feature_map: Any
    preprocess_ms: float
    inference_ms: float


class DinoV3TimmExtractor:
    """One resident ViT that returns normalized spatial patch embeddings."""

    def __init__(self, config: DinoV3TimmConfig):
        config.validate()
        self.config = config
        try:
            import torch
            import timm
            from timm.models.eva import checkpoint_filter_fn
        except ImportError as error:
            raise ImportError("PyTorch and timm>=1.0.28 are required for DINOv3") from error
        self._torch = torch
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = torch.device(config.device)
        model = timm.create_model(
            config.model_name,
            pretrained=False,
            dynamic_img_size=True,
        )
        state = torch.load(
            Path(config.checkpoint).expanduser(),
            map_location="cpu",
            weights_only=True,
        )
        filtered = checkpoint_filter_fn(state, model)
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"DINOv3 checkpoint mismatch: missing={missing} unexpected={unexpected}"
            )
        self.model = model.eval().to(self.device)
        self.patch_size = 16
        self.feature_dim = int(model.embed_dim)
        self._mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device
        ).view(1, 3, 1, 1)

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def extract_batch(self, images_rgb: tuple[np.ndarray, ...]) -> tuple[DenseFeatureResult, ...]:
        """Extract dense features for object crops in one GPU forward pass."""

        if not images_rgb:
            return ()
        images = tuple(np.asarray(image) for image in images_rgb)
        if any(image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 for image in images):
            raise ValueError("DINOv3 inputs must be uint8 RGB images with shape (H, W, 3)")
        torch = self._torch
        preprocess_started = perf_counter()
        tensors = []
        for image in images:
            tensor = torch.from_numpy(np.ascontiguousarray(image)).to(
                self.device, non_blocking=True
            )
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            tensors.append(torch.nn.functional.interpolate(
                tensor,
                size=(self.config.input_height, self.config.input_width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ))
        tensor = torch.cat(tensors, dim=0)
        tensor = (tensor - self._mean) / self._std
        self._synchronize()
        preprocess_ms = (perf_counter() - preprocess_started) * 1e3

        inference_started = perf_counter()
        amp_enabled = self.config.use_amp and self.device.type == "cuda"
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            tokens = self.model.forward_features(tensor)
        self._synchronize()
        inference_ms = (perf_counter() - inference_started) * 1e3
        prefix_tokens = int(self.model.num_prefix_tokens)
        patches = tokens[:, prefix_tokens:]
        grid_height = self.config.input_height // self.patch_size
        grid_width = self.config.input_width // self.patch_size
        if patches.shape[1:] != (grid_height * grid_width, self.feature_dim):
            raise RuntimeError(
                f"unexpected DINOv3 patch tokens: {tuple(patches.shape)}"
            )
        feature_maps = patches.reshape(
            len(images), grid_height, grid_width, self.feature_dim
        )
        feature_maps = torch.nn.functional.normalize(feature_maps.float(), dim=-1)
        return tuple(
            DenseFeatureResult(
                feature_map=feature_maps[index:index + 1],
                preprocess_ms=preprocess_ms / len(images),
                inference_ms=inference_ms / len(images),
            )
            for index in range(len(images))
        )

    def extract(self, image_rgb: np.ndarray) -> DenseFeatureResult:
        """Compatibility wrapper for one RGB image."""

        return self.extract_batch((image_rgb,))[0]
