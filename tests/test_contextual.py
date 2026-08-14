import numpy as np
import pytest

from bandit_engine.contextual import (
    ContextualData,
    PolicyConfig,
    _calibrate_squarecb_gamma,
    _temporal_drift_diagnostics,
    candidate_features,
    chronological_split,
    default_policy_sweep,
    epsilon_greedy_distribution,
    observed_features,
    policy_distribution,
    squarecb_distribution,
)


def _data() -> ContextualData:
    return ContextualData(
        action=np.array([0, 1]),
        position=np.array([0, 1]),
        reward=np.array([1.0, 0.0]),
        behavior_propensity=np.array([0.5, 0.5]),
        base_features=np.array([[1, 2], [3, 4]], dtype=np.float32),
        affinities=np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        item_features=np.array([[10, 11], [20, 21]], dtype=np.float32),
        event_time=np.array([1, 2], dtype=np.int64),
        user_category_mappings=({}, {}),
    )


def test_observed_and_candidate_feature_shapes() -> None:
    data = _data()
    rows = np.array([0, 1])
    assert observed_features(data, rows).shape == (2, 7)
    assert candidate_features(data, rows).shape == (4, 7)


def test_epsilon_greedy_distribution() -> None:
    scores = np.array([[0.1, 0.9], [0.8, 0.2]])
    distribution = epsilon_greedy_distribution(scores, epsilon=0.2)
    assert distribution.sum(axis=1) == pytest.approx(np.ones(2))
    assert distribution[0] == pytest.approx([0.1, 0.9])
    assert distribution[1] == pytest.approx([0.9, 0.1])


def test_policy_distribution_requires_its_parameter() -> None:
    with pytest.raises(ValueError, match="gamma"):
        policy_distribution(
            np.array([[0.1, 0.9]]),
            PolicyConfig("invalid", "squarecb", matched_epsilon=0.01),
        )


def test_policy_sweep_matches_adyen_comparison() -> None:
    configs = default_policy_sweep()
    assert [config.name for config in configs] == [
        "epsilon-greedy-0.01",
        "epsilon-greedy-0.04",
        "epsilon-greedy-0.06",
        "squarecb-matched-0.01",
        "squarecb-matched-0.04",
        "squarecb-matched-0.06",
    ]


def test_squarecb_gamma_matches_effective_exploration() -> None:
    scores = np.array([[0.1, 0.9, 0.4], [0.8, 0.2, 0.3]])
    best = np.argmax(scores, axis=1)
    gaps = scores.max(axis=1, keepdims=True) - scores
    target = 0.04 * (1 - 1 / scores.shape[1])
    gamma = _calibrate_squarecb_gamma(gaps, best, target)
    distribution = squarecb_distribution(scores, gamma=gamma)
    actual = np.mean(1 - distribution[np.arange(len(scores)), best])
    assert actual == pytest.approx(target, rel=1e-8)


def test_squarecb_distribution_is_normalized_and_non_uniform() -> None:
    scores = np.array([[0.1, 0.9, 0.4], [0.8, 0.2, 0.3]])
    distribution = squarecb_distribution(scores, gamma=10.0)
    assert distribution.sum(axis=1) == pytest.approx(np.ones(2))
    assert np.all(distribution > 0)
    assert np.argmax(distribution, axis=1).tolist() == [1, 0]
    assert distribution[0, 0] < distribution[0, 2]


def test_squarecb_logged_propensity_matches_sampling_distribution() -> None:
    scores = np.array([[0.1, 0.9, 0.4]])
    distribution = squarecb_distribution(scores, gamma=10.0)[0]
    rng = np.random.default_rng(7)
    actions = rng.choice(3, size=20_000, p=distribution)
    empirical = np.bincount(actions, minlength=3) / len(actions)
    assert empirical == pytest.approx(distribution, abs=0.01)


def test_chronological_split_preserves_time_and_is_disjoint() -> None:
    event_time = np.array([50, 10, 40, 20, 30], dtype=np.int64)
    train, selection, final_test = chronological_split(
        event_time, train_fraction=0.4, selection_fraction=0.2
    )

    assert event_time[train].tolist() == [10, 20]
    assert event_time[selection].tolist() == [30]
    assert event_time[final_test].tolist() == [40, 50]
    assert len(set(train) | set(selection) | set(final_test)) == len(event_time)


def test_temporal_drift_reports_named_signals() -> None:
    drift = _temporal_drift_diagnostics(
        {"mean_reward": 0.01, "mean_prediction": 0.01},
        {"mean_reward": 0.02, "mean_prediction": 0.01},
        maximum_reward_rate_shift=0.1,
        maximum_prediction_bias=0.1,
    )
    assert drift["detected"]
    assert drift["signals"] == [
        "reward_rate_shift",
        "reward_model_prediction_bias",
    ]
