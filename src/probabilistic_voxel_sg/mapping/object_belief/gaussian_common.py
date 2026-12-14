"""Pooled training MLE Gaussian likelihoods; no online parameter fitting."""

from dataclasses import dataclass, replace
import math

from .reference_runtime import ReferenceRuntime


@dataclass(frozen=True)
class FixedGaussian:
    mu: float
    variance: float

    def __post_init__(self):
        if not math.isfinite(self.mu) or not math.isfinite(self.variance) or self.variance <= 0:
            raise ValueError("Gaussian mean/variance must be finite; variance must be positive")

    def logpdf(self, value):
        if not math.isfinite(value):
            raise ValueError("Gaussian residual must be finite")
        return -.5 * (math.log(2 * math.pi * self.variance)
                      + (value - self.mu) ** 2 / self.variance)

    def to_dict(self):
        return dict(mu=self.mu, variance=self.variance, source="pooled_training_mle")


class GaussianCommon(ReferenceRuntime):
    """Object existence from the geometric (depth residual) score.

    p(residual | present) is a Gaussian fitted once on pooled training frames;
    p(residual | removed) is uniform over removed_support. Their log ratio is
    accumulated per frame as log-odds.
    """
    model = "depth_gaussian_common_uniform_v1"
    fit_status = "fixed_common_gaussian_mle"
    reference_policy = "fixed_view_depth_common_gaussian_anchor"

    def _configure_model(self, data):
        if data.get("parameter_source") != "pooled_training_mle" or data.get("object_calibration") is not False:
            raise ValueError("common Gaussian requires fixed training parameters without calibration")
        low, high = (float(v) for v in data["removed_support"]["depth"])
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("removed_support.depth must be a finite interval")
        self.removed_support_width_m = high - low
        self.parameters = {"depth": FixedGaussian(data["parameters"]["depth"]["mu"],
                                                  data["parameters"]["depth"]["variance"])}
        # Per-frame evidence lower bound (default on).
        clip = data.get("clip_combined_evidence", True)
        if not isinstance(clip, bool):
            raise ValueError("clip_combined_evidence must be a boolean")
        self.clip_combined_evidence = clip
        self.policy = data["policy"]
        expected = dict(initial_log_odds=4., maximum_absolute_log_odds=4.,
                        deletion_log_odds=-2.2, minimum_combined_evidence_nats=-2.,
                        floor_enabled=False, time_discount=False)
        # Only the deletion threshold may differ, in (-L_max, 0).
        deletion = self.policy.get("deletion_log_odds")
        if not isinstance(deletion, (int, float)) or not -4. < float(deletion) < 0.:
            raise ValueError("deletion_log_odds must be in (-4, 0)")
        if set(self.policy) != set(expected) or any(self.policy[k] != v for k, v in expected.items()
                                                    if k != "deletion_log_odds"):
            raise ValueError("unsupported common Gaussian update policy")

    def _object_calibrated(self, key):
        return key in self._anchor_parameters and self.runtime_anchor(key) is not None

    def _observe_anchor(self, *args, **kwargs):
        tracker = super()._observe_anchor(*args, **kwargs)
        self._freeze(args[0].object_id)
        return tracker

    def _freeze(self, key):
        anchor = self.runtime_anchor(key)
        if anchor is None or key in self._anchor_parameters:
            return
        self._anchor_parameters[key] = dict(self.parameters)
        self._parameter_reference_timestamp[key] = anchor.timestamp_s
        self._runtime_anchors[key].needs_calibration = False
        self._save(key)

    def adopt_registration_reference(self, key, seed):
        """Transfer candidate stability and geometry without counting it twice."""
        tracker = seed.tracker
        if tracker.anchor is not None:
            anchor = tracker.anchor
            tracker.anchor = replace(anchor,
                snapshot=replace(anchor.snapshot, object_id=key),
                image=replace(anchor.image, object_id=key))
            self._epoch[key] = 1
        # The two-frame rule applies only to candidate admission. Later
        # movement/refresh (and a failed admission capture) uses normal policy.
        tracker.required_frames = self.config.anchor_stable_frames
        self._runtime_anchors[key] = tracker
        self._freeze(key)

    def publication_ready(self, key):
        """A graph-visible new identity must support future absence evidence."""
        return self._object_calibrated(key)

    def status(self):
        result = super().status()
        result.update(
            reason="공통 Gaussian · 레퍼런스 준비 완료" if self.ready else "구조물·물체 레퍼런스 준비 중",
            normal_condition="reference_stability_only_no_parameter_fitting",
            calibration_acceptance_policy="not_applicable_fixed_common_parameters",
            object_calibration=False, parameter_source="pooled_training_mle",
            parameters={c: p.to_dict() for c, p in self.parameters.items()},
            registration_reference_policy=dict(
                stable_observations=2, source="trusted_candidate_submap",
                publication_requires_reference=True,
                initial_and_refresh_stable_observations=self.config.anchor_stable_frames),
        )
        return result

    def anchor_status(self, key):
        result = super().anchor_status(key)
        result.update(object_calibration=False, parameter_source="pooled_training_mle")
        if not result["anchor_calibrated"]:
            result["fit_status"] = "reference_pending"
        return result
