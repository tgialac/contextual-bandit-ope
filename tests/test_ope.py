import numpy as np
import pytest

from bandit_engine.offline_validation import summarize_estimator_benchmark
from bandit_engine.ope import (
    ESTIMATOR_BACKEND,
    ESTIMATOR_ORDER,
    OpeInputs,
    direct_method,
    doubly_robust,
    effective_sample_size,
    estimate_policy_values,
    ips,
    snips,
)


def test_identical_policy_reduces_to_observed_mean() -> None:
    data = OpeInputs(
        reward=np.array([1.0, 0.0, 1.0, 1.0]),
        behavior_propensity=np.full(4, 0.5),
        evaluation_propensity=np.full(4, 0.5),
    )
    assert ips(data) == pytest.approx(0.75)
    assert snips(data) == pytest.approx(0.75)
    assert effective_sample_size(data) == pytest.approx(4.0)


def test_direct_and_doubly_robust() -> None:
    data = OpeInputs(
        reward=np.array([1.0, 0.0]),
        behavior_propensity=np.array([0.5, 0.5]),
        evaluation_propensity=np.array([0.5, 0.5]),
        q_logged=np.array([0.8, 0.2]),
        q_evaluation=np.array([0.7, 0.3]),
    )
    assert direct_method(data) == pytest.approx(0.5)
    assert doubly_robust(data) == pytest.approx(0.5)

    dm_only = OpeInputs(
        reward=data.reward,
        behavior_propensity=data.behavior_propensity,
        evaluation_propensity=data.evaluation_propensity,
        q_evaluation=data.q_evaluation,
    )
    assert direct_method(dm_only) == pytest.approx(0.5)


def test_obp_runs_estimators_in_documented_order() -> None:
    data = OpeInputs(
        reward=np.array([1.0, 0.0]),
        behavior_propensity=np.array([0.5, 0.5]),
        evaluation_propensity=np.array([0.25, 0.75]),
        q_logged=np.array([0.8, 0.2]),
        q_evaluation=np.array([0.6, 0.4]),
    )
    estimates = estimate_policy_values(data)

    assert ESTIMATOR_BACKEND == "obp-0.5.7"
    assert tuple(estimates) == ESTIMATOR_ORDER
    assert estimates == pytest.approx({"dm": 0.5, "ips": 0.25, "snips": 0.25, "dr": 0.4})


def test_rejects_nonpositive_behavior_propensity() -> None:
    data = OpeInputs(
        reward=np.array([1.0]),
        behavior_propensity=np.array([0.0]),
        evaluation_propensity=np.array([1.0]),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        ips(data)


def test_snips_rejects_zero_evaluation_support() -> None:
    data = OpeInputs(
        reward=np.array([1.0, 0.0]),
        behavior_propensity=np.array([0.5, 0.5]),
        evaluation_propensity=np.array([0.0, 0.0]),
    )
    with pytest.raises(ValueError, match="zero support"):
        snips(data)


def test_estimator_benchmark_summary_ranks_by_error() -> None:
    campaigns = [
        {
            "campaign": "one",
            "bts_on_policy_ground_truth": 1.0,
            "dm": 0.8,
            "ips": 1.0,
            "snips": 0.9,
            "dr": 0.7,
        },
        {
            "campaign": "two",
            "bts_on_policy_ground_truth": 2.0,
            "dm": 1.6,
            "ips": 2.0,
            "snips": 1.8,
            "dr": 1.4,
        },
    ]
    summary = summarize_estimator_benchmark(campaigns)
    assert summary["descriptive_ranking_by_mean_absolute_relative_error"][0] == "ips"
    assert not summary["statistically_independent"]
    assert summary["metrics"]["ips"]["rmse"] == 0.0
