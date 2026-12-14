"""Depth masks for camera-fixed robot parts absent from the arm mask."""

from __future__ import annotations

import math

import cv2
import numpy as np


def compose_static_occluder_exclusion(mask_2d, protected_mask=None):
    """Exclude a fixed silhouette without hiding current dynamic robot pixels."""
    exclusion = np.asarray(mask_2d, dtype=bool).copy()
    if exclusion.ndim != 2:
        raise ValueError("static occluder mask must be 2D")
    if protected_mask is None:
        return exclusion
    protected = np.asarray(protected_mask, dtype=bool)
    if protected.shape != exclusion.shape:
        raise ValueError("static occluder protected mask must match mask shape")
    exclusion &= ~protected
    return exclusion


class StaticHeadCalibrator:
    """Lock a bottom-anchored robot-head mask from multi-frame depth rules."""

    def __init__(
        self,
        *,
        warmup_frames=3,
        consensus_ratio=0.60,
        search_roi=(0.20, 0.72, 0.80, 1.00),
        strong_min_depth_m=0.45,
        strong_max_depth_m=0.65,
        grow_min_depth_m=0.45,
        grow_max_depth_m=0.89,
        min_component_pixels=100,
        min_strong_pixels=50,
        min_strong_ratio=0.40,
        component_left_join_gap_ratio=0.06,
        component_right_join_gap_ratio=0.18,
        rgb_expand_enabled=True,
        rgb_min_brightness=160,
        rgb_max_chroma=60,
        rgb_expand_margin_ratio=0.25,
        rgb_left_expand_margin_ratio=0.08,
        rgb_expand_top_margin_ratio=0.50,
        rgb_canny_low=45,
        rgb_canny_high=120,
        rgb_x_percentiles=(4.0, 99.0),
        rgb_min_pixels=200,
        dilation_px=5,
    ):
        self.warmup_frames = int(warmup_frames)
        self.consensus_ratio = float(consensus_ratio)
        self.search_roi = np.asarray(search_roi, dtype=np.float64).reshape(4)
        self.strong_min_depth_m = float(strong_min_depth_m)
        self.strong_max_depth_m = float(strong_max_depth_m)
        self.grow_min_depth_m = float(grow_min_depth_m)
        self.grow_max_depth_m = float(grow_max_depth_m)
        self.min_component_pixels = int(min_component_pixels)
        self.min_strong_pixels = int(min_strong_pixels)
        self.min_strong_ratio = float(min_strong_ratio)
        self.component_left_join_gap_ratio = float(
            component_left_join_gap_ratio
        )
        self.component_right_join_gap_ratio = float(
            component_right_join_gap_ratio
        )
        self.rgb_expand_enabled = bool(rgb_expand_enabled)
        self.rgb_min_brightness = int(rgb_min_brightness)
        self.rgb_max_chroma = int(rgb_max_chroma)
        self.rgb_expand_margin_ratio = float(rgb_expand_margin_ratio)
        self.rgb_left_expand_margin_ratio = float(
            rgb_left_expand_margin_ratio
        )
        self.rgb_expand_top_margin_ratio = float(
            rgb_expand_top_margin_ratio
        )
        self.rgb_canny_low = int(rgb_canny_low)
        self.rgb_canny_high = int(rgb_canny_high)
        self.rgb_x_percentiles = np.asarray(
            rgb_x_percentiles, dtype=np.float64
        ).reshape(2)
        self.rgb_min_pixels = int(rgb_min_pixels)
        self.dilation_px = int(dilation_px)
        self._validate_settings()

        self.successful_frames = 0
        self.rejected_frames = 0
        self.ready = False
        self.mask_2d = None
        self.last_candidate_mask = None
        self.last_diagnostics = {}
        self.last_debug_masks = {}
        self._votes = None

    def _validate_settings(self):
        if self.warmup_frames < 1:
            raise ValueError("head warmup_frames must be positive")
        if not 0.0 < self.consensus_ratio <= 1.0:
            raise ValueError("head consensus_ratio must be in (0, 1]")
        if (
            not np.isfinite(self.search_roi).all()
            or np.any(self.search_roi < 0.0)
            or np.any(self.search_roi > 1.0)
            or self.search_roi[0] >= self.search_roi[2]
            or self.search_roi[1] >= self.search_roi[3]
        ):
            raise ValueError("head search_roi must be valid normalized xyxy")
        depths = np.array(
            [
                self.grow_min_depth_m,
                self.strong_min_depth_m,
                self.strong_max_depth_m,
                self.grow_max_depth_m,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(depths).all() or np.any(depths < 0.0):
            raise ValueError("head depth ranges must be finite and non-negative")
        if not np.all(depths[:-1] <= depths[1:]):
            raise ValueError("head strong depth range must lie inside grow range")
        if self.min_component_pixels < 1 or self.min_strong_pixels < 1:
            raise ValueError("head minimum pixel counts must be positive")
        if not 0.0 < self.min_strong_ratio <= 1.0:
            raise ValueError("head min_strong_ratio must be in (0, 1]")
        if self.component_left_join_gap_ratio < 0.0:
            raise ValueError(
                "head component_left_join_gap_ratio must be non-negative"
            )
        if self.component_right_join_gap_ratio < 0.0:
            raise ValueError(
                "head component_right_join_gap_ratio must be non-negative"
            )
        if not 0 <= self.rgb_min_brightness <= 255:
            raise ValueError("head rgb_min_brightness must be in [0, 255]")
        if not 0 <= self.rgb_max_chroma <= 255:
            raise ValueError("head rgb_max_chroma must be in [0, 255]")
        if self.rgb_expand_margin_ratio < 0.0:
            raise ValueError("head rgb_expand_margin_ratio must be non-negative")
        if self.rgb_left_expand_margin_ratio < 0.0:
            raise ValueError(
                "head rgb_left_expand_margin_ratio must be non-negative"
            )
        if self.rgb_expand_top_margin_ratio < 0.0:
            raise ValueError(
                "head rgb_expand_top_margin_ratio must be non-negative"
            )
        if (
            not 0 <= self.rgb_canny_low < self.rgb_canny_high <= 255
        ):
            raise ValueError("head RGB Canny thresholds are invalid")
        if (
            not np.isfinite(self.rgb_x_percentiles).all()
            or self.rgb_x_percentiles[0] < 0.0
            or self.rgb_x_percentiles[1] > 100.0
            or self.rgb_x_percentiles[0] >= self.rgb_x_percentiles[1]
        ):
            raise ValueError("head rgb_x_percentiles must be increasing in [0, 100]")
        if self.rgb_min_pixels < 1:
            raise ValueError("head rgb_min_pixels must be positive")
        if self.dilation_px < 0:
            raise ValueError("head dilation_px must be non-negative")

    def _pixel_roi(self, shape):
        height, width = shape
        x1 = int(np.floor(self.search_roi[0] * width))
        y1 = int(np.floor(self.search_roi[1] * height))
        x2 = min(width, int(np.ceil(self.search_roi[2] * width)))
        y2 = min(height, int(np.ceil(self.search_roi[3] * height)))
        return x1, y1, x2, y2

    @staticmethod
    def _full_mask(shape, roi, region_mask):
        output = np.zeros(shape, dtype=bool)
        x1, y1, x2, y2 = roi
        output[y1:y2, x1:x2] = region_mask
        return output

    def _bottom_enclosed_rgb_region(self, rgb_edges, strong):
        """Return the largest Canny-bounded region attached only to ROI bottom."""
        # 머리는 화면 아래 경계에 붙어 있고 둥근 윗선과 양옆 경계로 둘러싸인다.
        # Canny 선을 조금 두껍게 해 작은 끊김을 막은 뒤, 선 사이의 빈 영역을
        # 연결 요소로 나누면 머리 내부는 아래쪽에만 닿는 큰 한 덩어리가 된다.
        barrier_size = max(3, self.dilation_px)
        if barrier_size % 2 == 0:
            barrier_size += 1
        barrier = cv2.dilate(
            (rgb_edges > 0).astype(np.uint8),
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (barrier_size, barrier_size)
            ),
        )
        free = (barrier == 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(free, 8)
        candidates = []
        height, width = free.shape
        for label in range(1, count):
            component = labels == label
            # 배경처럼 ROI의 위/좌/우로 열린 영역은 머리가 아니다. 화면
            # 아래에 붙은 닫힌 영역만 남기므로 옆 서랍 조각도 자연히 빠진다.
            if not np.any(component[-1]):
                continue
            if (
                np.any(component[0])
                or np.any(component[:, 0])
                or np.any(component[:, width - 1])
            ):
                continue
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.min_component_pixels:
                continue
            strong_pixels = int(np.count_nonzero(component & strong))
            if strong_pixels < self.min_strong_pixels:
                continue
            candidates.append((area, strong_pixels, label))
        if not candidates:
            return None, []
        candidates.sort(reverse=True)
        selected_label = candidates[0][2]
        records = [
            {
                "area": area,
                "strong_pixels": strong_pixels,
                "selected": label == selected_label,
            }
            for area, strong_pixels, label in candidates
        ]
        return labels == selected_label, records

    def build_candidate(self, depth, valid_depth_mask=None, rgb=None):
        """Find the head by depth, then complete its pale surface with RGB."""
        depth_image = np.asarray(depth, dtype=np.float32)
        if depth_image.ndim != 2:
            raise ValueError("head calibration depth must have shape HxW")
        if valid_depth_mask is None:
            valid = np.isfinite(depth_image) & (depth_image > 0.0)
        else:
            valid = np.asarray(valid_depth_mask, dtype=bool)
            if valid.shape != depth_image.shape:
                raise ValueError("head valid-depth mask shape mismatch")
            valid = valid & np.isfinite(depth_image)

        height, width = depth_image.shape
        x1, y1, x2, y2 = self._pixel_roi(depth_image.shape)
        region = depth_image[y1:y2, x1:x2]
        region_valid = valid[y1:y2, x1:x2]
        strong = (
            region_valid
            & (region >= self.strong_min_depth_m)
            & (region <= self.strong_max_depth_m)
        )
        grow = (
            region_valid
            & (region >= self.grow_min_depth_m)
            & (region <= self.grow_max_depth_m)
        )
        roi = (x1, y1, x2, y2)
        self.last_debug_masks = {
            "depth_strong": self._full_mask(depth_image.shape, roi, strong),
            "depth_grow": self._full_mask(depth_image.shape, roi, grow),
        }

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            grow.astype(np.uint8), 8
        )
        accepted_records = []
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.min_component_pixels:
                continue
            component = labels == label
            strong_count = int(np.count_nonzero(strong & component))
            strong_ratio = strong_count / float(area)
            if strong_count < self.min_strong_pixels:
                continue
            if strong_ratio < self.min_strong_ratio:
                continue
            yy, xx = np.nonzero(component)
            absolute_points = np.column_stack((xx + x1, yy + y1))
            bbox = (
                int(absolute_points[:, 0].min()),
                int(absolute_points[:, 1].min()),
                int(absolute_points[:, 0].max()),
                int(absolute_points[:, 1].max()),
            )
            accepted_records.append(
                {
                    "area": area,
                    "strong_pixels": strong_count,
                    "strong_ratio": strong_ratio,
                    "bbox": bbox,
                    "center_x": float(absolute_points[:, 0].mean()),
                    "points": absolute_points,
                }
            )

        # 가까운 서랍 잡음처럼 ROI 안의 다른 depth 조각까지 모두 합치지 않는다.
        # 화면 중앙에 가장 가까운 head seed에서 시작해, 실제로 근접한 조각만
        # 연결한다. 떨어진 조각은 충분히 가까운 depth여도 머리에서 제외된다.
        selected_indices = set()
        if accepted_records:
            roi_center_x = (x1 + x2 - 1) / 2.0
            primary = min(
                range(len(accepted_records)),
                key=lambda index: (
                    abs(accepted_records[index]["center_x"] - roi_center_x),
                    -accepted_records[index]["area"],
                ),
            )
            selected_indices.add(primary)
            left_join_gap = max(
                1.0, (x2 - x1) * self.component_left_join_gap_ratio
            )
            right_join_gap = max(
                1.0, (x2 - x1) * self.component_right_join_gap_ratio
            )
            changed = True
            while changed:
                changed = False
                for index, record in enumerate(accepted_records):
                    if index in selected_indices:
                        continue
                    bx1, by1, bx2, by2 = record["bbox"]
                    for selected_index in tuple(selected_indices):
                        ax1, ay1, ax2, ay2 = accepted_records[
                            selected_index
                        ]["bbox"]
                        dx = max(0, max(ax1, bx1) - min(ax2, bx2) - 1)
                        dy = max(0, max(ay1, by1) - min(ay2, by2) - 1)
                        gap_limit = (
                            left_join_gap
                            if record["center_x"]
                            < accepted_records[selected_index]["center_x"]
                            else right_join_gap
                        )
                        if math.hypot(dx, dy) <= gap_limit:
                            selected_indices.add(index)
                            changed = True
                            break

        diagnostics = {
            "search_roi_px": (x1, y1, x2, y2),
            "strong_pixels": int(np.count_nonzero(strong)),
            "grow_pixels": int(np.count_nonzero(grow)),
            "accepted_components": [
                dict(
                    {
                        key: value
                        for key, value in record.items()
                        if key != "points"
                    },
                    selected=index in selected_indices,
                )
                for index, record in enumerate(accepted_records)
            ],
        }
        if not selected_indices:
            diagnostics["reason"] = "no-strong-supported-component"
            self.last_diagnostics = diagnostics
            return None

        points = np.concatenate(
            [accepted_records[index]["points"] for index in selected_indices],
            axis=0,
        ).astype(np.int32)
        seed_left = int(points[:, 0].min())
        seed_right = int(points[:, 0].max())
        seed_top = int(points[:, 1].min())
        rgb_expand_mask = np.zeros(depth_image.shape, dtype=bool)
        rgb_edge_mask = np.zeros(depth_image.shape, dtype=bool)
        rgb_bottom_region = np.zeros(depth_image.shape, dtype=bool)
        bottom_region_records = []
        rgb_expand_bbox = None
        if self.rgb_expand_enabled and rgb is not None:
            rgb_image = np.asarray(rgb, dtype=np.uint8)
            if rgb_image.shape != (height, width, 3):
                raise ValueError("head calibration RGB must have shape HxWx3")

            # Depth seed가 찾은 머리 주변만 살핀다. 밝고 채도가 낮으며 머리
            # depth 범위에 있는 점을 이용해 passive-stereo의 끊긴 흰 표면을
            # 양옆으로 완성한다. 멀리 있는 흰 선반은 이 local window 밖이다.
            seed_width = max(1, seed_right - seed_left + 1)
            margin = int(math.ceil(seed_width * self.rgb_expand_margin_ratio))
            top_margin = max(
                self.dilation_px,
                int(
                    math.ceil(
                        (y2 - y1) * self.rgb_expand_top_margin_ratio
                    )
                ),
            )
            local_x1 = max(x1, seed_left - margin)
            local_x2 = min(x2, seed_right + margin + 1)
            local_y1 = max(y1, seed_top - top_margin)
            local_rgb = rgb_image[local_y1:y2, local_x1:local_x2]
            local_max = local_rgb.max(axis=2).astype(np.int16)
            local_min = local_rgb.min(axis=2).astype(np.int16)
            pale = (
                (local_max >= self.rgb_min_brightness)
                & ((local_max - local_min) <= self.rgb_max_chroma)
            )
            local_grow = grow[
                local_y1 - y1 : y2 - y1,
                local_x1 - x1 : local_x2 - x1,
            ]
            gray = cv2.cvtColor(local_rgb, cv2.COLOR_RGB2GRAY)
            rgb_edges = cv2.Canny(
                cv2.GaussianBlur(gray, (5, 5), 0),
                self.rgb_canny_low,
                self.rgb_canny_high,
            )
            rgb_edge_mask[local_y1:y2, local_x1:local_x2] = rgb_edges > 0
            local_strong = strong[
                local_y1 - y1 : y2 - y1,
                local_x1 - x1 : local_x2 - x1,
            ]
            enclosed, bottom_region_records = (
                self._bottom_enclosed_rgb_region(rgb_edges, local_strong)
            )
            if enclosed is not None:
                rgb_bottom_region[
                    local_y1:y2, local_x1:local_x2
                ] = enclosed
            # Canny 선 근처이면서 실제 머리 depth 범위인 밝은 점만 경계
            # 증거로 인정한다. 행별 증거가 가장 많은 위치가 둥근 윗선이다.
            edge_near = cv2.dilate(
                rgb_edges, np.ones((5, 5), dtype=np.uint8)
            ) > 0
            edge_evidence = pale & local_grow & edge_near
            row_counts = edge_evidence.sum(axis=1)
            row_positions = np.arange(len(row_counts), dtype=np.float64)
            seed_row = float(seed_top - local_y1)
            distance_scale = max(1.0, (y2 - y1) * 0.15)
            # 긴 선이라는 이유만으로 위쪽 선반 edge를 고르지 않도록 depth
            # seed와 가까운 edge에 가중치를 준다. 실제 머리 곡선처럼 훨씬
            # 강한 선은 깊이가 끊겨 seed보다 위에 있어도 선택될 수 있다.
            row_scores = row_counts / (
                1.0 + np.abs(row_positions - seed_row) / distance_scale
            )
            peak_row = int(np.argmax(row_scores)) if len(row_scores) else 0
            min_row_pixels = max(3, self.rgb_min_pixels // 10)
            if (
                int(np.count_nonzero(edge_evidence)) >= self.rgb_min_pixels
                and int(row_counts[peak_row]) >= min_row_pixels
            ):
                band_y1 = max(0, peak_row - 3)
                band_y2 = min(len(row_counts), peak_row + 4)
                band_y, band_x = np.nonzero(
                    edge_evidence[band_y1:band_y2]
                )
                if len(band_x) >= min_row_pixels:
                    absolute_x = band_x + local_x1
                    robust_right = float(
                        np.percentile(
                            absolute_x, self.rgb_x_percentiles[1]
                        )
                    )
                    head_top = peak_row + local_y1
                    left_boundary = int(
                        max(
                            local_x1,
                            math.floor(
                                seed_left
                                - seed_width
                                * self.rgb_left_expand_margin_ratio
                            ),
                        )
                    )
                    right_boundary = int(
                        min(local_x2 - 1, math.ceil(robust_right))
                    )
                    boundary_points = np.array(
                        [
                            [left_boundary, head_top],
                            [right_boundary, head_top],
                        ],
                        dtype=np.int32,
                    )
                    points = np.vstack((points, boundary_points))
                    evidence_y, evidence_x = np.nonzero(edge_evidence)
                    rgb_expand_mask[
                        evidence_y + local_y1,
                        evidence_x + local_x1,
                    ] = True
                    rgb_expand_bbox = (
                        left_boundary,
                        head_top,
                        right_boundary,
                        head_top,
                    )

        self.last_debug_masks["rgb_expand"] = rgb_expand_mask
        self.last_debug_masks["rgb_edge"] = rgb_edge_mask
        self.last_debug_masks["rgb_bottom_region"] = rgb_bottom_region
        left = int(points[:, 0].min())
        right = int(points[:, 0].max())
        if np.any(rgb_bottom_region):
            # 실제 둥근 Canny 윗선을 그대로 경계로 사용한다. 좌우 끝점만
            # 잇는 사다리꼴을 만들지 않으므로 가까운 서랍까지 덮지 않는다.
            candidate = rgb_bottom_region.astype(np.uint8)
            region_y, region_x = np.nonzero(rgb_bottom_region)
            left = int(region_x.min())
            right = int(region_x.max())
            candidate_top = int(region_y.min())
            candidate_source = "rgb-bottom-enclosed"
        else:
            points = np.vstack(
                (
                    points,
                    np.array(
                        [[left, y2 - 1], [right, y2 - 1]], dtype=np.int32
                    ),
                )
            )
            hull = cv2.convexHull(points.reshape(-1, 1, 2))
            candidate = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(candidate, hull, 1)
            candidate_top = int(points[:, 1].min())
            candidate_source = "depth-hull-fallback"
        if self.dilation_px > 0:
            size = 2 * self.dilation_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            candidate = cv2.dilate(candidate, kernel)
        candidate = candidate.astype(bool)
        self.last_debug_masks["candidate"] = candidate
        diagnostics.update(
            {
                "reason": "accepted",
                "candidate_source": candidate_source,
                "candidate_pixels": int(np.count_nonzero(candidate)),
                "candidate_bbox": (left, candidate_top, right, y2 - 1),
                "depth_seed_bbox": (
                    seed_left,
                    seed_top,
                    seed_right,
                    y2 - 1,
                ),
                "rgb_expand_pixels": int(np.count_nonzero(rgb_expand_mask)),
                "rgb_expand_bbox": rgb_expand_bbox,
                "rgb_bottom_regions": bottom_region_records,
            }
        )
        self.last_diagnostics = diagnostics
        return candidate

    def add(self, depth, valid_depth_mask=None, rgb=None):
        if self.ready:
            return True
        candidate = self.build_candidate(depth, valid_depth_mask, rgb=rgb)
        self.last_candidate_mask = candidate
        if candidate is None:
            self.rejected_frames += 1
            return False
        if self._votes is None:
            self._votes = np.zeros(candidate.shape, dtype=np.uint16)
        elif self._votes.shape != candidate.shape:
            raise ValueError("head calibration frame shape changed")
        self._votes += candidate.astype(np.uint16)
        self.successful_frames += 1
        if self.successful_frames >= self.warmup_frames:
            self.finalize()
        return self.ready

    def finalize(self):
        if self.ready:
            return True
        if self.successful_frames < self.warmup_frames:
            return False
        threshold = int(math.ceil(self.successful_frames * self.consensus_ratio))
        consensus = self._votes >= threshold
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            consensus.astype(np.uint8), 8
        )
        if count <= 1:
            self.rejected_frames += 1
            return False
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        locked = labels == largest
        if int(np.count_nonzero(locked)) < self.min_component_pixels:
            self.rejected_frames += 1
            return False
        self.mask_2d = locked
        self.ready = True
        return True

    @property
    def bbox(self):
        if not self.ready or self.mask_2d is None:
            return None
        yy, xx = np.nonzero(self.mask_2d)
        return int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())


def build_static_depth_occluder_mask(
    depth,
    *,
    normalized_roi,
    min_depth_m=0.45,
    max_depth_m=0.89,
    min_component_pixels=1000,
    fill_to_roi_bottom=True,
    dilation_px=5,
):
    """Use a near-depth seed to fill a camera-fixed robot-part silhouette."""
    depth_image = np.asarray(depth, dtype=np.float32)
    if depth_image.ndim != 2:
        raise ValueError("depth must have shape HxW")
    roi = np.asarray(normalized_roi, dtype=np.float64).reshape(4)
    if not np.isfinite(roi).all() or np.any(roi < 0.0) or np.any(roi > 1.0):
        raise ValueError("normalized_roi values must be in [0, 1]")
    if roi[0] >= roi[2] or roi[1] >= roi[3]:
        raise ValueError("normalized_roi must be [x_min, y_min, x_max, y_max]")
    if (
        not np.isfinite(min_depth_m)
        or not np.isfinite(max_depth_m)
        or min_depth_m < 0.0
        or min_depth_m > max_depth_m
    ):
        raise ValueError("static occluder depth range is invalid")
    if min_component_pixels < 1 or dilation_px < 0:
        raise ValueError("static occluder component settings are invalid")

    height, width = depth_image.shape
    x1 = int(np.floor(roi[0] * width))
    y1 = int(np.floor(roi[1] * height))
    x2 = min(width, int(np.ceil(roi[2] * width)))
    y2 = min(height, int(np.ceil(roi[3] * height)))
    output = np.zeros((height, width), dtype=bool)
    region = depth_image[y1:y2, x1:x2]
    seed = (
        np.isfinite(region)
        & (region >= float(min_depth_m))
        & (region <= float(max_depth_m))
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        seed.astype(np.uint8), 8
    )
    if count <= 1:
        return output
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[largest, cv2.CC_STAT_AREA]) < int(min_component_pixels):
        return output

    yy, xx = np.nonzero(labels == largest)
    points = np.column_stack((xx + x1, yy + y1)).astype(np.int32)
    if fill_to_roi_bottom:
        points = np.vstack(
            (
                points,
                np.array(
                    [
                        [int(xx.min()) + x1, y2 - 1],
                        [int(xx.max()) + x1, y2 - 1],
                    ],
                    dtype=np.int32,
                ),
            )
        )
    hull = cv2.convexHull(points.reshape(-1, 1, 2))
    cv2.fillConvexPoly(output.view(np.uint8), hull, 1)
    if dilation_px > 0:
        size = 2 * int(dilation_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        output = cv2.dilate(output.astype(np.uint8), kernel).astype(bool)
    return output
