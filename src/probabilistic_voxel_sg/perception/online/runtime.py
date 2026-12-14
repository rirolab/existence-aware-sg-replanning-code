"""Persistent GroundingDINO, MobileSAM and DINOv3 inference for live RGB."""

from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np

from probabilistic_voxel_sg.perception.detection import (
    GroundingDinoConfig,
    GroundingDinoDetector,
    GroundingDinoThresholds,
    load_grounding_dino_thresholds,
)
from probabilistic_voxel_sg.perception.segmentation import (
    MobileSamConfig,
    MobileSamSegmenter,
)
from probabilistic_voxel_sg.perception.features.dinov3_timm import (
    DinoV3TimmConfig,
    DinoV3TimmExtractor,
)
from probabilistic_voxel_sg.perception.features.object_similarity import pool_masked_feature
from probabilistic_voxel_sg.perception.features.masked_crop import (
    DinoAppearanceConfig,
    load_dino_appearance_config,
    masked_context_crop,
)
from probabilistic_voxel_sg.perception.tracking.contracts import Track2D

from .masa_client import MasaTrackingClient
from .person_mask import (
    ForegroundOcclusionConfig,
    PersonMaskResult,
    PersonMaskSegmenter,
)


@dataclass(frozen=True)
class LivePerceptionConfig:
    grounding_dino_repo: Path
    grounding_dino_config: Path
    grounding_dino_checkpoint: Path
    grounding_dino_text_encoder: Path
    mobile_sam_weights: Path
    dinov3_checkpoint: Path
    vocabulary: tuple[str, ...]
    device: str = "cuda"
    detector_thresholds: GroundingDinoThresholds = field(
        default_factory=load_grounding_dino_thresholds
    )
    appearance_config: DinoAppearanceConfig = field(
        default_factory=load_dino_appearance_config
    )
    masa_host: str = "127.0.0.1"
    masa_port: int = 15992
    foreground_occlusion: ForegroundOcclusionConfig = field(
        default_factory=ForegroundOcclusionConfig
    )
    person_segmentation_weights: Path | None = None
    person_segmentation_device: str = "0"

    def validate(self) -> None:
        if not self.vocabulary or any(not str(label).strip() for label in self.vocabulary):
            raise ValueError("vocabulary must contain one or more non-empty labels")
        if not 1 <= self.masa_port <= 65535:
            raise ValueError("masa_port must be in [1, 65535]")
        if self.foreground_occlusion.person_segmentation_enabled:
            if self.person_segmentation_weights is None:
                raise ValueError("person segmentation weights are required when enabled")


@dataclass(frozen=True)
class LiveInstance:
    """One fresh model observation, never read from an offline JSON/NPZ file."""

    track: Track2D
    mask: np.ndarray
    dino_feature: np.ndarray
    detector_score: float


@dataclass(frozen=True)
class LivePerceptionResult:
    """Fresh detections plus DINO features queried from prior object regions."""

    instances: tuple[LiveInstance, ...]
    query_features: dict[str, np.ndarray]
    query_support_pixels: dict[str, int]
    person_mask: PersonMaskResult
    stage_timings_ms: dict[str, float]


def _mask_weights(mask: np.ndarray, feature_width: int, feature_height: int) -> np.ndarray:
    """Downsample an instance mask to DINO patch weights."""

    try:
        import cv2
    except ImportError as error:
        raise ImportError("OpenCV is required for DINO mask pooling") from error
    return cv2.resize(
        np.asarray(mask, dtype=np.float32),
        (feature_width, feature_height),
        interpolation=cv2.INTER_AREA,
    )


class LivePerceptionEngine:
    """Models are loaded once; :meth:`infer` computes all evidence per frame."""

    def __init__(self, config: LivePerceptionConfig):
        config.validate()
        self.config = config
        self.detector = GroundingDinoDetector(
            GroundingDinoConfig(
                repo=config.grounding_dino_repo,
                model_config=config.grounding_dino_config,
                checkpoint=config.grounding_dino_checkpoint,
                text_encoder=config.grounding_dino_text_encoder,
                device=config.device,
                box_threshold=config.detector_thresholds.box_threshold,
                text_threshold=config.detector_thresholds.text_threshold,
                nms_iou=config.detector_thresholds.nms_iou,
            )
        )
        self.segmenter = MobileSamSegmenter(
            MobileSamConfig(weights=config.mobile_sam_weights, device=config.device)
        )
        self.extractor = DinoV3TimmExtractor(
            DinoV3TimmConfig(checkpoint=config.dinov3_checkpoint, device=config.device)
        )
        self.tracker = MasaTrackingClient(config.masa_host, config.masa_port)
        self.person_segmenter = (
            PersonMaskSegmenter(
                weights=config.person_segmentation_weights,
                confidence=config.foreground_occlusion.person_confidence,
                image_size=config.foreground_occlusion.person_image_size,
                device=config.person_segmentation_device,
                half=config.foreground_occlusion.person_half,
            )
            if config.foreground_occlusion.person_segmentation_enabled
            else None
        )
        self._frame_index = 0
        self._request_session = None
        self._request_vocabulary = None
        self._request_vocabulary_revision = None
        self._retired_sessions = set()

    def configure_request(self, vocabulary, session_id, vocabulary_revision=0):
        """Switch prompt and start a new tracking sequence, not new model weights.

        Called under the server inference lock. MASA resets its tracker at frame 0.
        A stopped mapper's delayed request may not take ownership back.
        """
        if (not isinstance(vocabulary, list) or not vocabulary or len(vocabulary) > 256
                or any(not isinstance(label, str) or not label.strip() for label in vocabulary)
                or len(set(vocabulary)) != len(vocabulary)
                or not isinstance(session_id, str) or not session_id.strip()
                or not isinstance(vocabulary_revision, int) or vocabulary_revision < 0):
            raise ValueError("invalid vocabulary/session_id")
        if session_id in self._retired_sessions:
            raise ValueError("retired mapping session; stop old mapper")
        if session_id == self._request_session:
            if tuple(vocabulary) == self._request_vocabulary:
                if vocabulary_revision != self._request_vocabulary_revision:
                    raise ValueError("vocabulary revision does not match active mapping session")
                return
            if not (
                self._request_vocabulary_revision == 0
                and vocabulary_revision == 1
            ):
                raise ValueError("vocabulary may transition once from calibration to runtime")
            self._request_vocabulary = tuple(vocabulary)
            self._request_vocabulary_revision = vocabulary_revision
            self._frame_index = 0
            return
        if session_id != self._request_session:
            if self._request_session is not None:
                self._retired_sessions.add(self._request_session)
            self._request_session = session_id
            self._request_vocabulary = tuple(vocabulary)
            self._request_vocabulary_revision = vocabulary_revision
            self._frame_index = 0

    def _associate_and_segment(self, image_rgb: np.ndarray, detections):
        """Run independent MASA and MobileSAM work concurrently.

        Both consume the same GroundingDINO boxes.  Their outputs are joined
        later through MASA's ``source_detection_index``; neither depends on
        the other, so serial execution only added latency.
        """

        frame_index = self._frame_index
        self._frame_index += 1
        image_bgr = np.asarray(image_rgb)[..., ::-1].copy()
        parallel_started = perf_counter()

        def associate():
            started = perf_counter()
            tracks = self.tracker.associate(
                image_bgr, detections, frame_index=frame_index,
            )
            return tracks, (perf_counter() - started) * 1e3

        def segment():
            started = perf_counter()
            masks = self.segmenter.segment(image_rgb, detections)
            return masks, (perf_counter() - started) * 1e3

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pvsg-model") as workers:
            tracking_future = workers.submit(associate)
            segmentation_future = workers.submit(segment)
            tracks, masa_ms = tracking_future.result()
            masks, mobile_sam_ms = segmentation_future.result()
        return tracks, masks, masa_ms, mobile_sam_ms, (perf_counter() - parallel_started) * 1e3

    def infer(
        self,
        image_rgb: np.ndarray,
        *,
        feature_query_masks: dict[str, np.ndarray] | None = None,
        detector_box_threshold: float | None = None,
    ) -> LivePerceptionResult:
        """Run fresh detector → official MASA → MobileSAM → DINOv3 on one image."""

        started = perf_counter()
        stage_started = perf_counter()
        detections = self.detector.detect(
            image_rgb, self._request_vocabulary or self.config.vocabulary,
            **({"box_threshold": detector_box_threshold} if detector_box_threshold is not None else {}),
        )
        detector_ms = (perf_counter() - stage_started) * 1e3
        tracks, masks, masa_ms, mobile_sam_ms, masa_sam_parallel_ms = (
            self._associate_and_segment(image_rgb, detections)
        )
        person_result = (
            self.person_segmenter.infer(image_rgb)
            if self.person_segmenter is not None
            else PersonMaskResult(
                mask=np.zeros(image_rgb.shape[:2], dtype=bool),
                person_count=0, inference_ms=None, state="OFF",
            )
        )
        if any(track.source_detection_index >= len(masks) for track in tracks):
            raise RuntimeError("MASA returned a track without its source detection mask")
        stage_started = perf_counter()
        instance_inputs = [
            (track, masks[track.source_detection_index]) for track in tracks
        ]
        crop_inputs = []
        for track, instance in instance_inputs:
            crop = masked_context_crop(
                image_rgb, instance.mask,
                context_fraction=self.config.appearance_config.context_fraction,
            )
            if crop is None:
                raise RuntimeError("MobileSAM returned an empty instance mask")
            crop_inputs.append(("instance", track, instance, crop))
        for query_id, query_mask in (feature_query_masks or {}).items():
            mask = np.asarray(query_mask, dtype=np.bool_)
            if mask.shape != image_rgb.shape[:2]:
                raise ValueError("feature query mask must match RGB image")
            crop = masked_context_crop(
                image_rgb, mask,
                context_fraction=self.config.appearance_config.context_fraction,
            )
            if crop is not None:
                crop_inputs.append(("query", str(query_id), mask, crop))
        crop_prepare_ms = (perf_counter() - stage_started) * 1e3
        stage_started = perf_counter()
        dense_results = self.extractor.extract_batch(
            tuple(item[3].rgb for item in crop_inputs)
        )
        dinov3_total_ms = (perf_counter() - stage_started) * 1e3
        dinov3_preprocess_ms = float(sum(result.preprocess_ms for result in dense_results))
        dinov3_inference_ms = float(sum(result.inference_ms for result in dense_results))
        stage_started = perf_counter()
        download_ms = 0.0
        instances_list: list[LiveInstance] = []
        query_features: dict[str, np.ndarray] = {}
        query_support_pixels: dict[str, int] = {}
        for (kind, identifier, instance_or_mask, crop), dense_result in zip(crop_inputs, dense_results):
            download_started = perf_counter()
            dense = dense_result.feature_map[0].detach().cpu().numpy()
            download_ms += (perf_counter() - download_started) * 1000
            feature_height, feature_width = dense.shape[:2]
            weights = _mask_weights(crop.mask, feature_width, feature_height)
            if float(np.sum(weights)) <= 0.0:
                continue
            feature = pool_masked_feature(dense, weights)
            if kind == "instance":
                track = identifier
                instance = instance_or_mask
                instances_list.append(LiveInstance(
                    track=track,
                    mask=np.asarray(instance.mask, dtype=np.bool_),
                    dino_feature=feature,
                    detector_score=float(instance.detection.score),
                ))
            else:
                query_id = str(identifier)
                query_features[query_id] = feature
                query_support_pixels[query_id] = int(np.count_nonzero(instance_or_mask))
        pooling_ms = (perf_counter() - stage_started) * 1e3
        return LivePerceptionResult(
            instances=tuple(instances_list),
            query_features=query_features,
            query_support_pixels=query_support_pixels,
            person_mask=person_result,
            stage_timings_ms={
                **getattr(self.detector, 'last_timings_ms', {}),
                **getattr(self.segmenter, 'last_timings_ms', {}),
                **getattr(self.tracker, 'last_timings_ms', {}),
                'dino_download_ms': download_ms,
                'dino_pool_cpu_ms': pooling_ms - download_ms,
                "grounding_dino_ms": detector_ms,
                "masa_ms": masa_ms,
                "mobile_sam_ms": mobile_sam_ms,
                "masa_mobile_sam_parallel_ms": masa_sam_parallel_ms,
                "person_segmentation_ms": (
                    0.0 if person_result.inference_ms is None
                    else person_result.inference_ms
                ),
                "dinov3_preprocess_ms": dinov3_preprocess_ms,
                "dinov3_inference_ms": dinov3_inference_ms,
                "dinov3_total_ms": dinov3_total_ms,
                "dino_crop_prepare_ms": crop_prepare_ms,
                "dino_pooling_ms": pooling_ms,
                "perception_total_ms": (perf_counter() - started) * 1e3,
            },
        )
