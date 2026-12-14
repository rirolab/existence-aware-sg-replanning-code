"""Model-independent calibration, visualization, and recording helpers."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from .sam2_online_tracker import SeedCandidate, normalize_points


MASK_COLOR = (0, 155, 255)
GUIDE_BACKGROUND = (24, 27, 33)
GUIDE_TEXT = (225, 229, 235)
GUIDE_MUTED = (155, 163, 175)
GUIDE_ACCENT = (80, 210, 255)


class RuntimeState(str, Enum):
    WAITING_FRAME = "WAITING_FRAME"
    CALIBRATING = "CALIBRATING"
    SEED_PREVIEW = "SEED_PREVIEW"
    TRACKING = "TRACKING"
    LOST = "LOST"


def robot_mask_guide_lines(
    state: RuntimeState | str,
    *,
    publishing_enabled: bool,
) -> tuple[str, ...]:
    """Return state-specific operator instructions for the live window."""
    state = RuntimeState(state)
    publish_text = "Mask publish: ON" if publishing_enabled else "Mask publish: OFF"

    if state == RuntimeState.WAITING_FRAME:
        return (
            "WAITING FOR RGB-D",
            "Start the bag/camera and frame bridge.",
            "",
            publish_text,
            "Q / Esc: quit",
        )
    if state == RuntimeState.CALIBRATING:
        return (
            "STEP 1/3  CHECK PROMPT POINTS",
            "GREEN (+): robot parts to include",
            "RED (-): objects/background to exclude",
            "LEFT click: add GREEN robot point",
            "RIGHT click: add RED exclude point",
            "P / Enter: build mask preview",
            "",
            "U / Backspace: undo LAST point only",
            "C: clear ALL points, including preset",
            "R: reset tracker and recalibrate",
            "Q / Esc: quit",
        )
    if state == RuntimeState.SEED_PREVIEW:
        return (
            "STEP 2/3  REVIEW ORANGE MASK",
            "Must include base + arm",
            "Must include BOTH grippers",
            "Must exclude held objects/background",
            "",
            "A / Enter: approve and start",
            "Mouse edit: return to STEP 1",
            "C: clear all points",
            "R: discard preview and recalibrate",
            "Q / Esc: quit",
        )
    if state == RuntimeState.TRACKING:
        return (
            "STEP 3/3  TRACKING",
            "ORANGE: current robot mask",
            publish_text,
            "",
            "Watch for a missing gripper/arm",
            "Watch for mask transfer to objects",
            "R: stop tracking and recalibrate",
            "Q / Esc: quit",
        )
    return (
        "TRACKING LOST",
        "Mask is not being committed/published.",
        "",
        "R: return to calibration",
        "Q / Esc: quit",
    )


def opencv_gui_backend(build_information: Optional[str] = None) -> Optional[str]:
    """Return the compiled OpenCV GUI backend, or None for headless builds."""
    information = (
        cv2.getBuildInformation()
        if build_information is None
        else str(build_information)
    )
    for line in information.splitlines():
        stripped = line.strip()
        if stripped.startswith("GUI:"):
            backend = stripped.split(":", 1)[1].strip()
            return None if not backend or backend.upper() == "NONE" else backend
    return None


@dataclass
class PreviewSeed:
    candidate: SeedCandidate
    source_frame: dict
    bgr: np.ndarray


class CalibrationController:
    """Pure calibration state and point editing used by the OpenCV UI."""

    def __init__(self, positive_points=(), negative_points=()):
        self.positive_points = list(
            normalize_points(positive_points, "positive")
        )
        self.negative_points = list(
            normalize_points(negative_points, "negative")
        )
        self._history = []
        self.state = RuntimeState.WAITING_FRAME
        self.preview: Optional[PreviewSeed] = None

    def frame_ready(self):
        if self.state == RuntimeState.WAITING_FRAME:
            self.state = RuntimeState.CALIBRATING

    def _invalidate_preview(self):
        self.preview = None
        if self.state == RuntimeState.SEED_PREVIEW:
            self.state = RuntimeState.CALIBRATING

    def add_point(self, kind: str, x: float, y: float):
        point = normalize_points([(x, y)], kind)[0]
        if kind == "positive":
            self.positive_points.append(point)
        elif kind == "negative":
            self.negative_points.append(point)
        else:
            raise ValueError("point kind must be positive or negative")
        self._history.append(kind)
        self._invalidate_preview()

    def undo(self) -> bool:
        if not self._history:
            return False
        kind = self._history.pop()
        points = (
            self.positive_points if kind == "positive" else self.negative_points
        )
        points.pop()
        self._invalidate_preview()
        return True

    def clear_points(self):
        self.positive_points.clear()
        self.negative_points.clear()
        self._history.clear()
        self._invalidate_preview()

    def set_preview(self, preview: PreviewSeed):
        self.preview = preview
        self.state = RuntimeState.SEED_PREVIEW

    def start_tracking(self):
        if self.preview is None:
            raise RuntimeError("seed preview must be approved before tracking")
        self.state = RuntimeState.TRACKING

    def restart(self):
        self.preview = None
        self.state = RuntimeState.CALIBRATING

    def mark_lost(self):
        self.state = RuntimeState.LOST


def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("IPC RGB must have shape HxWx3 and dtype uint8")
    return np.ascontiguousarray(rgb[:, :, ::-1])


def count_dropped(previous_seq: Optional[int], current_seq: int) -> int:
    if previous_seq is None:
        return 0
    return max(0, int(current_seq) - int(previous_seq) - 1)


def is_minimally_trusted(
    mask: np.ndarray, object_score: float, score_threshold: float
) -> tuple[bool, str]:
    """First-stage safety check; richer temporal gates are a later phase."""
    if not np.any(np.asarray(mask, dtype=bool)):
        return False, "empty-mask"
    score = float(object_score)
    if not np.isfinite(score):
        return False, "non-finite-score"
    if score <= float(score_threshold):
        return False, "object-score"
    return True, "ok"


def blend_mask(bgr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    if mask is None:
        return bgr.copy()
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != bgr.shape[:2]:
        raise ValueError("overlay mask shape must match BGR frame")
    overlay = bgr.copy()
    color = np.empty_like(overlay)
    color[:] = MASK_COLOR
    overlay[mask] = cv2.addWeighted(
        bgr[mask], 0.42, color[mask], 0.58, 0.0
    )
    return overlay


def draw_points(
    image: np.ndarray,
    positive_points: Iterable[Sequence[float]],
    negative_points: Iterable[Sequence[float]],
) -> np.ndarray:
    image = image.copy()
    height, width = image.shape[:2]
    for x, y in positive_points:
        center = (round(float(x) * (width - 1)), round(float(y) * (height - 1)))
        cv2.circle(image, center, 7, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(image, center, 9, (0, 0, 0), 2, cv2.LINE_AA)
    for x, y in negative_points:
        center = (round(float(x) * (width - 1)), round(float(y) * (height - 1)))
        cv2.circle(image, center, 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(image, center, 9, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def draw_lines(image: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    output = image.copy()
    for index, line in enumerate(lines):
        origin = (12, 28 + index * 25)
        cv2.putText(
            output,
            str(line),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            str(line),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return output


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    width = int(width)
    if width <= 0:
        raise ValueError("panel width must be positive")
    scale = width / image.shape[1]
    height = max(1, round(image.shape[0] * scale))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def draw_guide_panel(
    height: int,
    width: int,
    lines: Sequence[str],
) -> np.ndarray:
    """Render a dedicated operator guide beside the RGB/mask panels."""
    height = max(1, int(height))
    width = max(1, int(width))
    panel = np.full((height, width, 3), GUIDE_BACKGROUND, dtype=np.uint8)
    cv2.putText(
        panel,
        "SAM2.1 ROBOT MASK - QUICK GUIDE",
        (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        GUIDE_ACCENT,
        1,
        cv2.LINE_AA,
    )
    cv2.line(panel, (14, 39), (width - 14, 39), (65, 71, 82), 1)

    y = 64
    for line in lines:
        text = str(line)
        if not text:
            y += 12
            continue
        color = (
            GUIDE_ACCENT
            if text.startswith(("STEP", "TRACKING LOST", "WAITING"))
            else GUIDE_TEXT
        )
        if text.startswith("Mask publish:"):
            color = (95, 220, 125) if text.endswith("ON") else GUIDE_MUTED
        cv2.putText(
            panel,
            text,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
        y += 24
        if y > height - 8:
            break
    return panel


def make_view(
    bgr: np.ndarray,
    *,
    mask: Optional[np.ndarray],
    positive_points,
    negative_points,
    lines: Sequence[str],
    panel_width: int,
    guide_lines: Optional[Sequence[str]] = None,
    guide_width: int = 430,
) -> np.ndarray:
    source = draw_points(bgr, positive_points, negative_points)
    overlay = draw_points(
        blend_mask(bgr, mask), positive_points, negative_points
    )
    source = draw_lines(source, ["RGB"] + list(lines))
    overlay = draw_lines(overlay, ["SAM2.1 robot mask"] + list(lines))
    panels = np.hstack(
        [resize_to_width(source, panel_width), resize_to_width(overlay, panel_width)]
    )
    if guide_lines is None:
        return panels
    guide = draw_guide_panel(panels.shape[0], guide_width, guide_lines)
    return np.hstack([panels, guide])


class MousePointEditor:
    """Map clicks in the left display panel to normalized prompt points."""

    def __init__(self, controller: CalibrationController, panel_width: int):
        self.controller = controller
        self.panel_width = int(panel_width)
        self.panel_height = 1

    def set_panel_height(self, panel_height: int):
        self.panel_height = max(1, int(panel_height))

    def __call__(self, event, x, y, _flags, _parameter):
        if self.controller.state not in {
            RuntimeState.CALIBRATING,
            RuntimeState.SEED_PREVIEW,
        }:
            return
        if not (0 <= x < self.panel_width and 0 <= y < self.panel_height):
            return
        normalized_x = x / max(1, self.panel_width - 1)
        normalized_y = y / max(1, self.panel_height - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.controller.add_point("positive", normalized_x, normalized_y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.controller.add_point("negative", normalized_x, normalized_y)


class RunRecorder:
    METRIC_FIELDS = (
        "wall_time",
        "source_seq",
        "state",
        "dropped",
        "coverage",
        "object_score",
        "predicted_iou",
        "inference_ms",
        "memory_ms",
        "total_ms",
        "memory_count",
        "published",
        "reason",
    )

    def __init__(
        self,
        root: Path,
        *,
        record_csv: bool,
        record_video: bool,
        video_fps: float,
    ):
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        self.output_dir = Path(root).expanduser().resolve() / run_name
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.record_csv = bool(record_csv)
        self.record_video = bool(record_video)
        self.video_fps = float(video_fps)
        if not np.isfinite(self.video_fps) or self.video_fps <= 0:
            raise ValueError("video_fps must be positive")
        self.csv_handle = None
        self.csv_writer = None
        self.video_writer = None
        self.video_shape = None
        self.last_video_write_at = None
        self.started_at = time.time()
        if self.record_csv:
            self.csv_handle = (self.output_dir / "frame_metrics.csv").open(
                "w", newline="", encoding="utf-8"
            )
            self.csv_writer = csv.DictWriter(
                self.csv_handle, fieldnames=self.METRIC_FIELDS
            )
            self.csv_writer.writeheader()

    def write_metric(self, row: dict):
        if self.csv_writer is None:
            return
        self.csv_writer.writerow({key: row.get(key) for key in self.METRIC_FIELDS})
        self.csv_handle.flush()

    def write_video(self, panel: np.ndarray):
        if not self.record_video:
            return
        now = time.monotonic()
        if (
            self.last_video_write_at is not None
            and now - self.last_video_write_at < 1.0 / self.video_fps
        ):
            return
        height, width = panel.shape[:2]
        if self.video_writer is None:
            self.video_shape = (height, width)
            self.video_writer = cv2.VideoWriter(
                str(self.output_dir / "tracking.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.video_fps,
                (width, height),
            )
            if not self.video_writer.isOpened():
                raise RuntimeError("failed to open tracking video writer")
        if self.video_shape != (height, width):
            raise RuntimeError("display panel shape changed during recording")
        self.video_writer.write(panel)
        self.last_video_write_at = now

    def save_calibration(
        self, preview: PreviewSeed, *, acceptance_ms: float, config_path: Path
    ):
        suffix = datetime.now().strftime("%H%M%S_%f")
        directory = self.output_dir / (
            f"calibration_seq_{preview.candidate.source_seq}_{suffix}"
        )
        directory.mkdir(parents=True, exist_ok=False)
        cv2.imwrite(str(directory / "source_bgr.png"), preview.bgr)
        cv2.imwrite(
            str(directory / "approved_mask.png"),
            preview.candidate.mask.astype(np.uint8) * 255,
        )
        overlay = draw_points(
            blend_mask(preview.bgr, preview.candidate.mask),
            preview.candidate.positive_points,
            preview.candidate.negative_points,
        )
        cv2.imwrite(str(directory / "approved_overlay.jpg"), overlay)
        metadata = {
            "source_seq": preview.candidate.source_seq,
            "coverage": preview.candidate.coverage,
            "positive_points": [list(point) for point in preview.candidate.positive_points],
            "negative_points": [list(point) for point in preview.candidate.negative_points],
            "candidate_ms": preview.candidate.inference_ms,
            "dense_mask_acceptance_ms": float(acceptance_ms),
            "frame_shape": list(preview.bgr.shape),
            "hfov": float(preview.source_frame["hfov"]),
            "config": str(config_path),
        }
        (directory / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def close(self, summary: dict):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.csv_handle is not None:
            self.csv_handle.close()
            self.csv_handle = None
        summary = dict(summary)
        summary["started_at_unix"] = self.started_at
        summary["ended_at_unix"] = time.time()
        (self.output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
