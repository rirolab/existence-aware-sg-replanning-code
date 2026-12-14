"""Startup-only top-height estimates; never mutate source masks or geometry."""

from dataclasses import dataclass, field, replace
import numpy as np

from .masks import dilate_foreground_mask


@dataclass
class BBoxTopCalibrator:
    required_observations: int = 3
    minimum_points: int = 50
    minimum_retained_fraction: float = .2
    stability_m: float = .02
    margin_m: float = 0.0
    upper_m: float | None = field(default=None, init=False)
    _tops: list[float] = field(default_factory=list, init=False, repr=False)
    reason: str = field(default="collecting", init=False)

    def __post_init__(self):
        if self.required_observations < 1 or self.minimum_points < 1:
            raise ValueError("height calibration counts must be positive")
        if not 0 < self.minimum_retained_fraction <= 1:
            raise ValueError("minimum retained fraction must be in (0, 1]")
        if not np.isfinite([self.stability_m, self.margin_m]).all() or min(self.stability_m, self.margin_m) < 0:
            raise ValueError("height stability and margin must be finite and nonnegative")

    @property
    def ready(self) -> bool:
        return self.upper_m is not None

    def observe(self, clean_z: np.ndarray, raw_count: int) -> None:
        if self.ready:
            return
        z = np.asarray(clean_z, dtype=float)
        z = z[np.isfinite(z)]
        if len(z) < self.minimum_points or len(z) / max(raw_count, 1) < self.minimum_retained_fraction:
            self._tops.clear()
            self.reason = "insufficient_clean_points"
            return
        self._tops.append(float(np.quantile(z, .99)))
        self._tops = self._tops[-self.required_observations:]
        if len(self._tops) < self.required_observations:
            self.reason = "collecting"
        elif np.ptp(self._tops) > self.stability_m:
            self.reason = "unstable_height"
        else:
            self.upper_m = float(np.median(self._tops) + self.margin_m)
            self.reason = "locked"

    def status(self) -> dict:
        return {"state": self.reason, "upper_m": self.upper_m,
                "observations": len(self._tops)}


def lower_bbox_top(box, upper_m: float | None):
    """Return a new AABB changing only z_max, or retain a safe original box."""
    if box is None or upper_m is None or not np.isfinite(upper_m):
        return box
    if not box.min_xyz[2] < upper_m < box.max_xyz[2]:
        return box
    maximum = box.max_xyz.copy()
    maximum[2] = upper_m
    return replace(box, max_xyz=maximum)


def movable_exclusion_mask(observations, labels, shape, minimum_score, *, foreground_margin_px=0):
    """Union confident movable masks and expand using the shared content margin."""
    result = np.zeros(shape, dtype=bool)
    for observation in observations:
        if observation.label in labels and observation.detector_score >= minimum_score:
            result |= observation.mask
    return dilate_foreground_mask(result, foreground_margin_px)
