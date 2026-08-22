import numpy as np
import pytest

from bandit_engine.contextual import (
    ContextualData,
    PolicyConfig,
    _action_space_breakdown,
    _calibrate_squarecb_gamma,
    _comparison_baseline,
    _materialize_squarecb_configs,
    _principal_safety_gate,
    _temporal_drift_diagnostics,
    candidate_features,
    chronological_split,
    default_policy_sweep,
    epsilon_greedy_distribution,
    nonuniform_gamma_sweep,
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


def test_default_policy_sweep_matches_baseline_comparison() -> None:
    configs = default_policy_sweep()
    assert [config.name for config in configs] == [
        "epsilon-greedy-0.01",
        "epsilon-greedy-0.04",
        "epsilon-greedy-0.06",
        "squarecb-matched-0.01",
        "squarecb-matched-0.04",
        "squarecb-matched-0.06",
    ]


def test_nonuniform_gamma_sweep_keeps_expected_gammas() -> None:
    configs = nonuniform_gamma_sweep()
    assert [config.name for config in configs] == [
        "epsilon-greedy-0.01",
        "epsilon-greedy-0.04",
        "epsilon-greedy-0.06",
        "squarecb-gamma-1k",
        "squarecb-gamma-4k",
        "squarecb-gamma-7k",
        "squarecb-gamma-10k",
        "squarecb-gamma-50k",
    ]
    assert [config.gamma for config in configs[3:]] == [
        1_000.0,
        4_000.0,
        7_000.0,
        10_000.0,
        50_000.0,
    ]
    assert [config.matched_epsilon for config in configs[3:]] == [None, None, None, None, None]


def test_materialize_preserves_explicit_gamma() -> None:
    class Model:
        def predict(self, features: np.ndarray) -> np.ndarray:
            return np.tile(np.array([0.1, 0.9]), len(features) // 2)

    config = nonuniform_gamma_sweep()[3]
    materialized = _materialize_squarecb_configs(
        Model(),
        _data(),
        np.array([0, 1]),
        (config,),
        prediction_batch_size=2,
    )

    assert materialized[0].gamma == 1_000.0


def test_comparison_baseline_uses_measured_exploration_for_fixed_gamma() -> None:
    configs = {config.epsilon: config for config in default_policy_sweep()[:3]}
    squarecb = nonuniform_gamma_sweep()[3]
    diagnostics = {
        "epsilon-greedy-0.01": {"effective_exploration_rate": 0.01},
        "epsilon-greedy-0.04": {"effective_exploration_rate": 0.04},
        "epsilon-greedy-0.06": {"effective_exploration_rate": 0.06},
        squarecb.name: {"effective_exploration_rate": 0.045},
    }

    baseline = _comparison_baseline(squarecb, configs, diagnostics)

    assert baseline.name == "epsilon-greedy-0.04"


def test_action_space_breakdown_reports_target_and_logged_exploration() -> None:
    breakdown = _action_space_breakdown(
        np.array([2, 2, 4, 4], dtype=np.int64),
        np.array([0.1, 0.3, 0.2, 0.4]),
        np.array([True, False, True, False]),
        np.ones(4),
        np.array([1.0, 0.0, 1.0, 0.0]),
    )

    assert breakdown["2"]["rows"] == 2
    assert breakdown["2"]["target_effective_exploration_rate"] == pytest.approx(0.2)
    assert breakdown["2"]["logged_non_greedy_rate"] == pytest.approx(0.5)
    assert breakdown["2"]["exploration_reward_snips"] == pytest.approx(1.0)
    assert breakdown["2"]["exploitation_reward_snips"] == pytest.approx(0.0)
    assert breakdown["4"]["target_effective_exploration_rate"] == pytest.approx(0.3)


def test_action_space_breakdown_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError, match="positive"):
        _action_space_breakdown(
            np.array([0, 2], dtype=np.int64),
            np.array([0.1, 0.2]),
            np.array([True, False]),
            np.ones(2),
            np.array([1.0, 0.0]),
        )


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


def _comparison_bounds(
    iid_lower: float,
    block_lower: float,
    *,
    iid_upper: float = 0.002,
    block_upper: float = 0.002,
) -> tuple[dict, dict]:
    comparison = {
        estimator: {"estimate": 0.001, "lower": iid_lower, "upper": iid_upper}
        for estimator in ("ips", "snips")
    }
    time_block = {
        "intervals": {
            estimator: {"estimate": 0.001, "lower": block_lower, "upper": block_upper}
            for estimator in ("ips", "snips")
        }
    }
    return comparison, time_block


def test_principal_safety_gate_requires_iid_and_time_block_non_inferiority() -> None:
    comparison, time_block = _comparison_bounds(iid_lower=0.0001, block_lower=-0.0006)
    blocking_reasons, warnings, gate = _principal_safety_gate(
        comparison,
        time_block,
        {"detected": False, "signals": []},
        non_inferiority_margin=0.0005,
        require_guarded_test_on_temporal_drift=True,
    )

    assert blocking_reasons == []
    assert warnings == ["principal_non_inferiority_inconclusive"]
    assert not gate["passed"]
    assert gate["status"] == "inconclusive"
    assert gate["principal_non_inferiority"]["threshold"] == -0.0005


def test_principal_safety_gate_accepts_prespecified_margin() -> None:
    comparison, time_block = _comparison_bounds(iid_lower=-0.0004, block_lower=-0.0003)
    blocking_reasons, warnings, gate = _principal_safety_gate(
        comparison,
        time_block,
        {"detected": False, "signals": []},
        non_inferiority_margin=0.0005,
        require_guarded_test_on_temporal_drift=True,
    )

    assert blocking_reasons == []
    assert warnings == []
    assert gate["passed"]
    assert gate["status"] == "passed"
    assert all(
        check["passed"] for check in gate["principal_non_inferiority"]["estimators"].values()
    )


def test_principal_safety_gate_routes_drift_to_guarded_test_unless_overridden() -> None:
    comparison, time_block = _comparison_bounds(iid_lower=0.0001, block_lower=0.0001)
    drift = {"detected": True, "signals": ["reward_rate_shift"]}

    blocking_reasons, warnings, guarded_gate = _principal_safety_gate(
        comparison,
        time_block,
        drift,
        non_inferiority_margin=0.0,
        require_guarded_test_on_temporal_drift=True,
    )
    override_blocking, override_warnings, override_gate = _principal_safety_gate(
        comparison,
        time_block,
        drift,
        non_inferiority_margin=0.0,
        require_guarded_test_on_temporal_drift=False,
    )

    assert blocking_reasons == []
    assert warnings == ["temporal_drift_detected"]
    assert guarded_gate["temporal_drift"]["requires_guarded_test"]
    assert override_blocking == []
    assert override_warnings == []
    assert override_gate["passed"]
    assert not override_gate["temporal_drift"]["requires_guarded_test"]


def test_principal_safety_gate_rejects_evidence_of_harm() -> None:
    comparison, time_block = _comparison_bounds(
        iid_lower=-0.002,
        block_lower=-0.002,
        iid_upper=-0.001,
        block_upper=-0.001,
    )
    blocking_reasons, warnings, gate = _principal_safety_gate(
        comparison,
        time_block,
        {"detected": False, "signals": []},
        non_inferiority_margin=0.0005,
        require_guarded_test_on_temporal_drift=True,
    )

    assert blocking_reasons == ["principal_harm_detected"]
    assert warnings == []
    assert gate["status"] == "failed"


def test_principal_safety_gate_rejects_invalid_margin() -> None:
    comparison, time_block = _comparison_bounds(iid_lower=0.0, block_lower=0.0)
    with pytest.raises(ValueError, match="non-inferiority margin"):
        _principal_safety_gate(
            comparison,
            time_block,
            {"detected": False, "signals": []},
            non_inferiority_margin=-0.001,
            require_guarded_test_on_temporal_drift=True,
        )
