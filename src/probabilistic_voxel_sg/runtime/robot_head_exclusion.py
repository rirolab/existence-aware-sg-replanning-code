"""Adapter for the existing RGB-D static robot-head calibration algorithm."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from robot_mask.static_occluder import StaticHeadCalibrator


@dataclass(frozen=True)
class RobotHeadExclusionConfig:
    enabled: bool = True
    warmup_frames: int = 3
    max_attempt_frames: int = 12
    consensus_ratio: float = .60
    search_roi: tuple = (.20, .72, .80, 1.0)
    strong_depth_range_m: tuple = (.45, .65)
    grow_depth_range_m: tuple = (.45, .89)
    min_component_pixels: int = 100
    min_strong_pixels: int = 50
    min_strong_ratio: float = .40
    component_left_join_gap_ratio: float = .06
    component_right_join_gap_ratio: float = .18
    rgb_expand_enabled: bool = True
    rgb_min_brightness: int = 160
    rgb_max_chroma: int = 60
    rgb_expand_margin_ratio: float = .25
    rgb_left_expand_margin_ratio: float = .08
    rgb_expand_top_margin_ratio: float = .50
    rgb_canny_low: int = 45
    rgb_canny_high: int = 120
    rgb_x_percentiles: tuple = (4., 99.)
    rgb_min_pixels: int = 200
    dilation_px: int = 5
    exclude_rgb_below_head: bool = True
    rgb_boundary_margin_px: int = 0

    def validate(self):
        if self.warmup_frames < 1 or self.max_attempt_frames < self.warmup_frames:
            raise ValueError("head max_attempt_frames must cover warmup_frames")


def load_robot_head_exclusion_config(path: str | Path) -> RobotHeadExclusionConfig:
    import yaml
    values = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("robot_head_exclusion")
    if not isinstance(values, dict):
        raise ValueError("robot-head config must contain robot_head_exclusion")
    def pair(name, default):
        return tuple(values.get(name, default))
    config = RobotHeadExclusionConfig(
        enabled=bool(values.get("enabled", True)), warmup_frames=int(values.get("warmup_frames", 3)),
        max_attempt_frames=int(values.get("max_attempt_frames", 12)), consensus_ratio=float(values.get("consensus_ratio", .60)),
        search_roi=pair("search_roi", (.20,.72,.80,1.0)), strong_depth_range_m=pair("strong_depth_range_m", (.45,.65)),
        grow_depth_range_m=pair("grow_depth_range_m", (.45,.89)), min_component_pixels=int(values.get("min_component_pixels",100)),
        min_strong_pixels=int(values.get("min_strong_pixels",50)), min_strong_ratio=float(values.get("min_strong_ratio",.40)),
        component_left_join_gap_ratio=float(values.get("component_left_join_gap_ratio",.06)), component_right_join_gap_ratio=float(values.get("component_right_join_gap_ratio",.18)),
        rgb_expand_enabled=bool(values.get("rgb_expand_enabled",True)), rgb_min_brightness=int(values.get("rgb_min_brightness",160)), rgb_max_chroma=int(values.get("rgb_max_chroma",60)),
        rgb_expand_margin_ratio=float(values.get("rgb_expand_margin_ratio",.25)), rgb_left_expand_margin_ratio=float(values.get("rgb_left_expand_margin_ratio",.08)), rgb_expand_top_margin_ratio=float(values.get("rgb_expand_top_margin_ratio",.50)),
        rgb_canny_low=int(values.get("rgb_canny_low",45)), rgb_canny_high=int(values.get("rgb_canny_high",120)), rgb_x_percentiles=pair("rgb_x_percentiles",(4.,99.)), rgb_min_pixels=int(values.get("rgb_min_pixels",200)),
        dilation_px=int(values.get("dilation_px",5)), exclude_rgb_below_head=bool(values.get("exclude_rgb_below_head",True)), rgb_boundary_margin_px=int(values.get("rgb_boundary_margin_px",0)),
    )
    config.validate(); return config


class RobotHeadExclusion:
    """Baseline depth seed + pale RGB/Canny edge head silhouette, not URDF."""
    def __init__(self, config):
        config.validate(); self.config=config; self._attempts=0
        self._calibrator=StaticHeadCalibrator(
            warmup_frames=config.warmup_frames, consensus_ratio=config.consensus_ratio, search_roi=config.search_roi,
            strong_min_depth_m=config.strong_depth_range_m[0], strong_max_depth_m=config.strong_depth_range_m[1],
            grow_min_depth_m=config.grow_depth_range_m[0], grow_max_depth_m=config.grow_depth_range_m[1],
            min_component_pixels=config.min_component_pixels, min_strong_pixels=config.min_strong_pixels, min_strong_ratio=config.min_strong_ratio,
            component_left_join_gap_ratio=config.component_left_join_gap_ratio, component_right_join_gap_ratio=config.component_right_join_gap_ratio,
            rgb_expand_enabled=config.rgb_expand_enabled, rgb_min_brightness=config.rgb_min_brightness, rgb_max_chroma=config.rgb_max_chroma,
            rgb_expand_margin_ratio=config.rgb_expand_margin_ratio, rgb_left_expand_margin_ratio=config.rgb_left_expand_margin_ratio, rgb_expand_top_margin_ratio=config.rgb_expand_top_margin_ratio,
            rgb_canny_low=config.rgb_canny_low, rgb_canny_high=config.rgb_canny_high, rgb_x_percentiles=config.rgb_x_percentiles,
            rgb_min_pixels=config.rgb_min_pixels, dilation_px=config.dilation_px)
    @property
    def mask(self): return self._calibrator.mask_2d
    @property
    def ready(self): return bool(self._calibrator.ready)
    @property
    def calibration_complete(self): return self.ready
    @property
    def failed(self): return not self.ready and self._attempts >= self.config.max_attempt_frames
    def update(self, depth_m, rgb=None):
        if not self.config.enabled: return None
        if self.failed: return None
        if not self.ready:
            self._attempts += 1; self._calibrator.add(depth_m, rgb=rgb)
        return self.mask
    def model_rgb_boundary_row(self):
        if self.mask is None or not self.config.exclude_rgb_below_head: return None
        rows=np.flatnonzero(np.any(self.mask,axis=1))
        return None if not len(rows) else min(self.mask.shape[0],int(rows.min())+self.config.rgb_boundary_margin_px)
    def model_rgb_exclusion_mask(self):
        boundary=self.model_rgb_boundary_row()
        if boundary is None: return None
        result=np.zeros_like(self.mask,dtype=bool); result[boundary:]=True; return result


def draw_robot_head_exclusion_overlay(image_bgr, *, head_mask, model_rgb_exclusion, boundary_row):
    output=np.asarray(image_bgr).copy(); layer=output.copy()
    if model_rgb_exclusion is not None: layer[np.asarray(model_rgb_exclusion,dtype=bool)]=(0,0,0)
    layer[np.asarray(head_mask,dtype=bool)]=(0,0,255)
    output=cv2.addWeighted(layer,.62,output,.38,0.0)
    if boundary_row is not None and boundary_row < output.shape[0]: cv2.line(output,(0,boundary_row),(output.shape[1]-1,boundary_row),(0,255,255),2)
    return output
