"""Standalone Grounding DINO inference adapter."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter
from typing import Sequence

import numpy as np

from probabilistic_voxel_sg.core import Detection2D

from .postprocess import class_aware_nms, clamp_normalized_cxcywh, phrase_to_label


@dataclass(frozen=True)
class GroundingDinoConfig:
    repo: Path
    model_config: Path
    checkpoint: Path
    text_encoder: Path
    device: str = "cuda"
    box_threshold: float = 0.30
    text_threshold: float = 0.25
    nms_iou: float = 0.50
    input_short_side: int = 800
    input_max_size: int = 1333
    amp: bool = True

    def validate(self) -> None:
        for label, path in (
            ("repository", self.repo),
            ("model config", self.model_config),
            ("checkpoint", self.checkpoint),
            ("text encoder", self.text_encoder),
        ):
            if not Path(path).expanduser().exists():
                raise FileNotFoundError(f"Grounding DINO {label} not found: {path}")
        for name, value in (
            ("box_threshold", self.box_threshold),
            ("text_threshold", self.text_threshold),
            ("nms_iou", self.nms_iou),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


class GroundingDinoDetector:
    """One resident Grounding DINO model accepting a dynamic vocabulary."""

    def __init__(self, config: GroundingDinoConfig):
        config.validate()
        self.config = config
        repo = str(Path(config.repo).expanduser().resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)

        try:
            import torch
            from PIL import Image
            import groundingdino.datasets.transforms as transforms
            from groundingdino.models import build_model
            from groundingdino.util.misc import clean_state_dict
            from groundingdino.util.slconfig import SLConfig
            from groundingdino.util.utils import get_phrases_from_posmap
        except ImportError as exc:
            raise ImportError(
                "Grounding DINO dependencies are unavailable; install the perception "
                "extra and the local GroundingDINO package"
            ) from exc

        self._torch = torch
        self._image_type = Image
        self._get_phrase = get_phrases_from_posmap
        args = SLConfig.fromfile(str(Path(config.model_config).expanduser()))
        args.device = config.device
        args.text_encoder_type = str(Path(config.text_encoder).expanduser())
        args.use_checkpoint = False
        args.use_transformer_ckpt = False
        model = build_model(args)
        checkpoint = torch.load(
            str(Path(config.checkpoint).expanduser()), map_location="cpu"
        )
        model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
        self.model = model.eval().to(config.device)
        self._transform = transforms.Compose(
            [
                transforms.RandomResize(
                    [config.input_short_side], max_size=config.input_max_size
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225],
                ),
            ]
        )

    def detect(
        self, image_rgb: np.ndarray, vocabulary: Sequence[str], *, box_threshold: float | None = None
    ) -> list[Detection2D]:
        threshold = self.config.box_threshold if box_threshold is None else float(box_threshold)
        if not np.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError("box_threshold must lie in (0, 1)")
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Grounding DINO input must be a uint8 RGB image")
        labels = [str(label).strip() for label in vocabulary]
        if not labels or any(not label for label in labels):
            raise ValueError("Grounding DINO vocabulary must contain labels")
        caption = ". ".join(labels).lower() + "."
        timings = {}
        started = perf_counter()
        tensor, _ = self._transform(self._image_type.fromarray(image), None)
        tensor = tensor.to(self.config.device)
        if self.config.device.startswith("cuda"):
            self._torch.cuda.synchronize()
        timings['gdino_preprocess_upload_ms'] = (perf_counter() - started) * 1000
        started = perf_counter()
        use_amp = self.config.amp and self.config.device.startswith("cuda")
        amp_context = (
            self._torch.autocast(device_type="cuda", dtype=self._torch.float16)
            if use_amp
            else nullcontext()
        )
        with self._torch.inference_mode(), amp_context:
            outputs = self.model(tensor[None], captions=[caption])
        logits = outputs["pred_logits"].sigmoid()[0].cpu()
        boxes = outputs["pred_boxes"][0].cpu()
        timings['gdino_forward_download_ms'] = (perf_counter() - started) * 1000
        started = perf_counter()
        keep = logits.max(dim=1).values > threshold
        tokenized = self.model.tokenizer(caption)
        height, width = image.shape[:2]
        detections: list[Detection2D] = []
        for box, logit in zip(boxes[keep], logits[keep]):
            phrase = self._get_phrase(
                logit > self.config.text_threshold,
                tokenized,
                self.model.tokenizer,
            )
            label = phrase_to_label(phrase, labels)
            bbox = clamp_normalized_cxcywh(box.numpy(), width=width, height=height)
            if label is None or bbox is None:
                continue
            detections.append(
                Detection2D(bbox, label, float(logit.max().item()))
            )
        result = class_aware_nms(detections, self.config.nms_iou)
        timings['gdino_postprocess_ms'] = (perf_counter() - started) * 1000
        self.last_timings_ms = timings
        return result
