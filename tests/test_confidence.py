import numpy as np
import pytest

from bandit_engine.confidence import (
    direct_method_confidence_interval,
    doubly_robust_confidence_interval,
    independent_mean_difference_interval,
    ips_confidence_interval,
    mean_confidence_interval,
    paired_policy_difference_interval,
    paired_policy_difference_time_block_interval,
    snips_confidence_interval,
)
from bandit_engine.ope import OpeInputs


def test_constant_mean_has_zero_width_interval() -> None:
    interval = mean_confidence_interval(np.ones(100))
    assert interval.estimate == 1.0
    assert interval.lower == 1.0
    assert interval.upper == 1.0


def test_ips_and_snips_match_for_identical_policy() -> None:
    inputs = OpeInputs(
        reward=np.array([1.0, 0.0, 1.0, 0.0]),
        behavior_propensity=np.full(4, 0.5),
        evaluation_propensity=np.full(4, 0.5),
    )
    assert ips_confidence_interval(inputs).estimate == pytest.approx(0.5)
    assert snips_confidence_interval(inputs).estimate == pytest.approx(0.5)


def test_dm_and_dr_confidence_estimates() -> None:
    inputs = OpeInputs(
        reward=np.array([1.0, 0.0]),
        behavior_propensity=np.full(2, 0.5),
        evaluation_propensity=np.full(2, 0.5),
        q_logged=np.array([0.8, 0.2]),
        q_evaluation=np.array([0.7, 0.3]),
    )
    assert direct_method_confidence_interval(inputs).estimate == pytest.approx(0.5)
    assert doubly_robust_confidence_interval(inputs).estimate == pytest.approx(0.5)


def test_independent_difference_estimate() -> None:
    interval = independent_mean_difference_interval(
        treatment=np.array([1.0, 1.0, 0.0, 1.0]),
        control=np.array([0.0, 0.0, 1.0, 0.0]),
    )
    assert interval.estimate == pytest.approx(0.5)
    assert interval.lower < interval.estimate < interval.upper


def test_paired_policy_difference_supports_primary_estimators() -> None:
    baseline = OpeInputs(
        reward=np.array([1.0, 0.0, 1.0, 0.0]),
        behavior_propensity=np.full(4, 0.5),
        evaluation_propensity=np.full(4, 0.25),
        q_logged=np.full(4, 0.5),
        q_evaluation=np.full(4, 0.4),
    )
    challenger = OpeInputs(
        reward=baseline.reward,
        behavior_propensity=baseline.behavior_propensity,
        evaluation_propensity=np.full(4, 0.5),
        q_logged=baseline.q_logged,
        q_evaluation=np.full(4, 0.6),
    )

    assert paired_policy_difference_interval(
        challenger, baseline, estimator="ips"
    ).estimate == pytest.approx(0.25)
    assert paired_policy_difference_interval(
        challenger, baseline, estimator="snips"
    ).estimate == pytest.approx(0.0)


def test_time_block_bootstrap_preserves_paired_policy_difference() -> None:
    reward = np.tile([1.0, 0.0], 10)
    baseline = OpeInputs(
        reward=reward,
        behavior_propensity=np.full(20, 0.5),
        evaluation_propensity=np.full(20, 0.25),
    )
    challenger = OpeInputs(
        reward=reward,
        behavior_propensity=baseline.behavior_propensity,
        evaluation_propensity=np.full(20, 0.5),
    )
    event_time = np.repeat(np.arange(10, dtype=np.int64), 2) * 3_600_000_000

    interval, blocks = paired_policy_difference_time_block_interval(
        challenger,
        baseline,
        event_time,
        estimator="ips",
        n_bootstrap=200,
    )
    assert blocks == 10
    assert interval.estimate == pytest.approx(0.25)
    assert interval.lower == pytest.approx(0.25)
    assert interval.upper == pytest.approx(0.25)
