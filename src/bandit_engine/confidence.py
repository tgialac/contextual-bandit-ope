from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
import numpy.typing as npt

from bandit_engine.ope import OpeInputs

FloatArray = npt.NDArray[np.float64]
EstimatorName = Literal["dm", "ips", "snips", "dr"]


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    lower: float
    upper: float
    standard_error: float

    def as_dict(self) -> dict[str, float]:
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "standard_error": self.standard_error,
        }


def _from_influence_values(values: FloatArray, confidence: float) -> ConfidenceInterval:
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("at least two one-dimensional observations are required")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    estimate = float(values.mean())
    standard_error = float(values.std(ddof=1) / np.sqrt(len(values)))
    critical = NormalDist().inv_cdf(0.5 + confidence / 2)
    return ConfidenceInterval(
        estimate=estimate,
        lower=estimate - critical * standard_error,
        upper=estimate + critical * standard_error,
        standard_error=standard_error,
    )


def mean_confidence_interval(values: FloatArray, confidence: float = 0.95) -> ConfidenceInterval:
    return _from_influence_values(np.asarray(values, dtype=np.float64), confidence)


def ips_confidence_interval(inputs: OpeInputs, confidence: float = 0.95) -> ConfidenceInterval:
    data = inputs.validated()
    return _from_influence_values(data.importance_weight * data.reward, confidence)


def snips_confidence_interval(inputs: OpeInputs, confidence: float = 0.95) -> ConfidenceInterval:
    data = inputs.validated()
    weights = data.importance_weight
    weight_mean = float(weights.mean())
    if weight_mean <= 0:
        raise ValueError("evaluation policy has zero support in logged data")
    estimate = float(np.dot(weights, data.reward) / weights.sum())
    influence = weights * (data.reward - estimate) / weight_mean
    centered = _from_influence_values(influence, confidence)
    return ConfidenceInterval(
        estimate=estimate,
        lower=estimate + centered.lower,
        upper=estimate + centered.upper,
        standard_error=centered.standard_error,
    )


def direct_method_confidence_interval(
    inputs: OpeInputs, confidence: float = 0.95
) -> ConfidenceInterval:
    data = inputs.validated()
    if data.q_evaluation is None:
        raise ValueError("q_evaluation is required for Direct Method")
    return _from_influence_values(data.q_evaluation, confidence)


def doubly_robust_confidence_interval(
    inputs: OpeInputs, confidence: float = 0.95
) -> ConfidenceInterval:
    data = inputs.validated()
    if data.q_logged is None or data.q_evaluation is None:
        raise ValueError("q_logged and q_evaluation are required for Doubly Robust")
    influence = data.q_evaluation + data.importance_weight * (data.reward - data.q_logged)
    return _from_influence_values(influence, confidence)


def _estimator_pseudo_outcomes(inputs: OpeInputs, estimator: EstimatorName) -> FloatArray:
    data = inputs.validated()
    if estimator == "ips":
        return data.importance_weight * data.reward
    if estimator == "snips":
        weights = data.importance_weight
        weight_mean = float(weights.mean())
        if weight_mean <= 0:
            raise ValueError("evaluation policy has zero support in logged data")
        estimate = float(np.dot(weights, data.reward) / weights.sum())
        return estimate + weights * (data.reward - estimate) / weight_mean
    if estimator == "dm":
        if data.q_evaluation is None:
            raise ValueError("q_evaluation is required for Direct Method")
        return data.q_evaluation
    if data.q_logged is None or data.q_evaluation is None:
        raise ValueError("q_logged and q_evaluation are required for Doubly Robust")
    return data.q_evaluation + data.importance_weight * (data.reward - data.q_logged)


def paired_policy_difference_interval(
    challenger: OpeInputs,
    baseline: OpeInputs,
    *,
    estimator: EstimatorName,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    challenger_data = challenger.validated()
    baseline_data = baseline.validated()
    if len(challenger_data.reward) != len(baseline_data.reward):
        raise ValueError("paired policies must use the same number of logged events")
    if not np.array_equal(challenger_data.reward, baseline_data.reward) or not np.array_equal(
        challenger_data.behavior_propensity, baseline_data.behavior_propensity
    ):
        raise ValueError("paired policies must use the same logged feedback")
    difference = _estimator_pseudo_outcomes(
        challenger_data, estimator
    ) - _estimator_pseudo_outcomes(baseline_data, estimator)
    return _from_influence_values(difference, confidence)


def paired_policy_difference_time_block_interval(
    challenger: OpeInputs,
    baseline: OpeInputs,
    event_time_microseconds: npt.NDArray[np.int64],
    *,
    estimator: Literal["ips", "snips"],
    confidence: float = 0.95,
    block_hours: int = 1,
    n_bootstrap: int = 2_000,
    seed: int = 12345,
) -> tuple[ConfidenceInterval, int]:
    """Cluster bootstrap a paired OPE difference over wall-clock time blocks."""
    challenger_data = challenger.validated()
    baseline_data = baseline.validated()
    if len(challenger_data.reward) != len(baseline_data.reward):
        raise ValueError("paired policies must use the same number of logged events")
    if not np.array_equal(challenger_data.reward, baseline_data.reward) or not np.array_equal(
        challenger_data.behavior_propensity, baseline_data.behavior_propensity
    ):
        raise ValueError("paired policies must use the same logged feedback")
    event_time = np.asarray(event_time_microseconds)
    if event_time.ndim != 1 or len(event_time) != len(challenger_data.reward):
        raise ValueError("event timestamps must match the logged feedback")
    if block_hours <= 0 or n_bootstrap < 100:
        raise ValueError("block_hours must be positive and n_bootstrap at least 100")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")

    block_width = block_hours * 3_600_000_000
    _, block_index = np.unique(event_time // block_width, return_inverse=True)
    n_blocks = int(block_index.max()) + 1
    if n_blocks < 5:
        raise ValueError("at least five time blocks are required")

    reward = challenger_data.reward
    challenger_weight = challenger_data.importance_weight
    baseline_weight = baseline_data.importance_weight
    block_rows = np.bincount(block_index, minlength=n_blocks).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(n_bootstrap, n_blocks))

    if estimator == "ips":
        contribution = (challenger_weight - baseline_weight) * reward
        block_sum = np.bincount(block_index, weights=contribution, minlength=n_blocks)
        bootstrap_values = block_sum[draws].sum(axis=1) / block_rows[draws].sum(axis=1)
        estimate = float(contribution.mean())
    else:
        challenger_reward = np.bincount(
            block_index, weights=challenger_weight * reward, minlength=n_blocks
        )
        challenger_denominator = np.bincount(
            block_index, weights=challenger_weight, minlength=n_blocks
        )
        baseline_reward = np.bincount(
            block_index, weights=baseline_weight * reward, minlength=n_blocks
        )
        baseline_denominator = np.bincount(block_index, weights=baseline_weight, minlength=n_blocks)
        bootstrap_values = challenger_reward[draws].sum(axis=1) / challenger_denominator[draws].sum(
            axis=1
        ) - baseline_reward[draws].sum(axis=1) / baseline_denominator[draws].sum(axis=1)
        estimate = float(
            np.dot(challenger_weight, reward) / challenger_weight.sum()
            - np.dot(baseline_weight, reward) / baseline_weight.sum()
        )

    tail = (1 - confidence) / 2
    return (
        ConfidenceInterval(
            estimate=estimate,
            lower=float(np.quantile(bootstrap_values, tail)),
            upper=float(np.quantile(bootstrap_values, 1 - tail)),
            standard_error=float(bootstrap_values.std(ddof=1)),
        ),
        n_blocks,
    )


def independent_mean_difference_interval(
    treatment: FloatArray,
    control: FloatArray,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    treatment = np.asarray(treatment, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    if treatment.ndim != 1 or control.ndim != 1 or len(treatment) < 2 or len(control) < 2:
        raise ValueError("treatment and control need at least two observations")
    estimate = float(treatment.mean() - control.mean())
    standard_error = float(
        np.sqrt(treatment.var(ddof=1) / len(treatment) + control.var(ddof=1) / len(control))
    )
    critical = NormalDist().inv_cdf(0.5 + confidence / 2)
    return ConfidenceInterval(
        estimate=estimate,
        lower=estimate - critical * standard_error,
        upper=estimate + critical * standard_error,
        standard_error=standard_error,
    )
