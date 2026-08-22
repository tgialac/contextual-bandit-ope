from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import polars as pl

from bandit_engine.policies import ZOZOTOWN_PRIORS, bernoulli_ts_action_distribution

if TYPE_CHECKING:
    from bandit_engine.ope import OpeInputs

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
PolicyName = Literal["epsilon-greedy", "squarecb"]


@dataclass(frozen=True)
class ContextualData:
    action: IntArray
    position: IntArray
    reward: FloatArray
    behavior_propensity: FloatArray
    base_features: npt.NDArray[np.float32]
    affinities: npt.NDArray[np.float32]
    item_features: npt.NDArray[np.float32]
    event_time: IntArray
    user_category_mappings: tuple[dict[str, int], ...]
    action_space_size: IntArray | None = None


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    policy: PolicyName
    epsilon: float | None = None
    gamma: float | None = None
    matched_epsilon: float | None = None


def _categorical_codes(series: pl.Series) -> npt.NDArray[np.float32]:
    return series.cast(pl.Categorical).to_physical().cast(pl.Float32).to_numpy()


def _category_mapping(series: pl.Series) -> dict[str, int]:
    categorical = series.cast(pl.Categorical)
    return {value: index for index, value in enumerate(categorical.cat.get_categories().to_list())}


def load_contextual_data(parquet_root: Path, campaign: str) -> ContextualData:
    data_path = parquet_root / f"open_bandit_dataset/random/{campaign}/{campaign}.parquet"
    item_path = parquet_root / f"open_bandit_dataset/random/{campaign}/item_context.parquet"
    schema = pl.scan_parquet(data_path).collect_schema().names()
    affinity_columns = [name for name in schema if name.startswith("user-item_affinity_")]
    user_columns = [f"user_feature_{index}" for index in range(4)]
    selected_columns = [
        "timestamp",
        "item_id",
        "position",
        "click",
        "propensity_score",
        *user_columns,
        *affinity_columns,
    ]
    frame = pl.read_parquet(data_path, columns=selected_columns)
    user_features = np.column_stack(
        [_categorical_codes(frame.get_column(column)) for column in user_columns]
    )
    user_category_mappings = tuple(
        _category_mapping(frame.get_column(column)) for column in user_columns
    )
    hour = frame.get_column("timestamp").str.slice(11, 2).cast(pl.Float32).to_numpy()
    base_features = np.column_stack([user_features, hour]).astype(np.float32, copy=False)
    affinities = frame.select(pl.col(affinity_columns).cast(pl.Float32)).to_numpy()

    item_frame = pl.read_parquet(item_path).sort("item_id")
    item_features = np.column_stack(
        [
            item_frame.get_column("item_feature_0").cast(pl.Float32).to_numpy(),
            *[
                _categorical_codes(item_frame.get_column(f"item_feature_{index}"))
                for index in range(1, 4)
            ],
        ]
    ).astype(np.float32, copy=False)
    return ContextualData(
        action=frame.get_column("item_id").to_numpy().astype(np.int64, copy=False),
        position=frame.get_column("position").to_numpy().astype(np.int64, copy=False) - 1,
        reward=frame.get_column("click").to_numpy().astype(np.float64, copy=False),
        behavior_propensity=frame.get_column("propensity_score").to_numpy(),
        base_features=base_features,
        affinities=affinities,
        item_features=item_features,
        event_time=frame.get_column("timestamp")
        .str.to_datetime(time_zone="UTC")
        .cast(pl.Int64)
        .to_numpy(),
        user_category_mappings=user_category_mappings,
    )


def chronological_split(
    event_time: IntArray,
    *,
    train_fraction: float = 0.6,
    selection_fraction: float = 0.2,
) -> tuple[IntArray, IntArray, IntArray]:
    if event_time.ndim != 1 or len(event_time) < 3:
        raise ValueError("event_time must contain at least three one-dimensional values")
    if not 0 < train_fraction < 1 or not 0 < selection_fraction < 1:
        raise ValueError("split fractions must be between zero and one")
    if train_fraction + selection_fraction >= 1:
        raise ValueError("train and selection fractions must leave a final-test split")
    order = np.argsort(event_time, kind="stable")
    train_end = int(len(order) * train_fraction)
    selection_end = int(len(order) * (train_fraction + selection_fraction))
    if train_end == 0 or selection_end == train_end or selection_end == len(order):
        raise ValueError("split fractions produce an empty partition")
    return order[:train_end], order[train_end:selection_end], order[selection_end:]


def observed_features(data: ContextualData, rows: IntArray) -> npt.NDArray[np.float32]:
    action = data.action[rows]
    selected_affinity = data.affinities[rows, action]
    return np.column_stack(
        [
            data.base_features[rows],
            action.astype(np.float32),
            data.position[rows].astype(np.float32),
            selected_affinity,
            data.item_features[action],
        ]
    ).astype(np.float32, copy=False)


def candidate_features(data: ContextualData, rows: IntArray) -> npt.NDArray[np.float32]:
    n_actions = data.item_features.shape[0]
    n_rows = len(rows)
    actions = np.tile(np.arange(n_actions, dtype=np.float32), n_rows)
    return np.column_stack(
        [
            np.repeat(data.base_features[rows], n_actions, axis=0),
            actions,
            np.repeat(data.position[rows].astype(np.float32), n_actions),
            data.affinities[rows].reshape(-1),
            np.tile(data.item_features, (n_rows, 1)),
        ]
    ).astype(np.float32, copy=False)


def epsilon_greedy_distribution(scores: FloatArray, epsilon: float) -> FloatArray:
    if scores.ndim != 2:
        raise ValueError("scores must be two-dimensional")
    if not 0 < epsilon <= 1:
        raise ValueError("epsilon must be in (0, 1]")
    distribution = np.full(scores.shape, epsilon / scores.shape[1], dtype=np.float64)
    best = np.argmax(scores, axis=1)
    distribution[np.arange(len(scores)), best] += 1 - epsilon
    return distribution


def squarecb_distribution(
    scores: FloatArray,
    *,
    gamma: float,
    mu: float | None = None,
) -> FloatArray:
    if scores.ndim != 2:
        raise ValueError("scores must be two-dimensional")
    if gamma <= 0:
        raise ValueError("gamma must be strictly positive")
    n_actions = scores.shape[1]
    mu = float(n_actions) if mu is None else mu
    if mu < n_actions:
        raise ValueError("mu must be at least the number of actions")

    best = np.argmax(scores, axis=1)
    best_score = scores[np.arange(len(scores)), best]
    gaps = best_score[:, None] - scores
    distribution = 1.0 / (mu + gamma * gaps)
    distribution[np.arange(len(scores)), best] = 0.0
    distribution[np.arange(len(scores)), best] = 1.0 - distribution.sum(axis=1)
    return distribution


def policy_distribution(scores: FloatArray, config: PolicyConfig) -> FloatArray:
    if config.policy == "epsilon-greedy":
        if config.epsilon is None:
            raise ValueError("epsilon-greedy requires epsilon")
        return epsilon_greedy_distribution(scores, config.epsilon)
    if config.policy == "squarecb":
        if config.gamma is None:
            raise ValueError("squarecb requires gamma")
        return squarecb_distribution(scores, gamma=config.gamma)
    raise ValueError(f"Unknown policy: {config.policy}")


def default_policy_sweep() -> tuple[PolicyConfig, ...]:
    epsilon_values = (0.01, 0.04, 0.06)
    return tuple(
        [
            PolicyConfig(
                f"epsilon-greedy-{epsilon:g}",
                "epsilon-greedy",
                epsilon=epsilon,
            )
            for epsilon in epsilon_values
        ]
        + [
            PolicyConfig(
                f"squarecb-matched-{epsilon:g}",
                "squarecb",
                matched_epsilon=epsilon,
            )
            for epsilon in epsilon_values
        ]
    )


def nonuniform_gamma_sweep() -> tuple[PolicyConfig, ...]:
    """Return the fixed-gamma non-uniform exploration sweep.

    The paper reports SquareCB learning-rate values of 1K, 4K, 7K, 10K, and
    50K alongside 1%, 4%, and 6% epsilon-greedy baselines.  The benchmark
    chooses each SquareCB comparison baseline from the measured effective
    exploration rates, because the paper's gamma values are not portable
    across reward models and datasets.
    """
    epsilon_configs = default_policy_sweep()[:3]
    squarecb_configs = tuple(
        PolicyConfig(
            name=f"squarecb-gamma-{int(gamma / 1000):g}k",
            policy="squarecb",
            gamma=gamma,
        )
        for gamma in (
            1_000.0,
            4_000.0,
            7_000.0,
            10_000.0,
            50_000.0,
        )
    )
    return epsilon_configs + squarecb_configs


def _calibrate_squarecb_gamma(
    score_gaps: FloatArray,
    best_action: IntArray,
    target_exploration_rate: float,
) -> float:
    if not 0 < target_exploration_rate < 1:
        raise ValueError("target exploration rate must be between zero and one")
    n_actions = score_gaps.shape[1]

    def exploration_rate(gamma: float) -> float:
        probability = 1.0 / (n_actions + gamma * score_gaps)
        probability[np.arange(len(probability)), best_action] = 0.0
        return float(probability.sum(axis=1).mean())

    lower = 0.0
    upper = 1.0
    while exploration_rate(upper) > target_exploration_rate:
        upper *= 10
        if upper > 1e15:
            raise ValueError("SquareCB cannot reach the requested exploration rate")
    for _ in range(40):
        midpoint = (lower + upper) / 2
        if exploration_rate(midpoint) > target_exploration_rate:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def _materialize_squarecb_configs(
    model: lgb.Booster,
    data: ContextualData,
    rows: IntArray,
    configs: tuple[PolicyConfig, ...],
    *,
    prediction_batch_size: int,
    calibration_rows: int = 50_000,
) -> tuple[PolicyConfig, ...]:
    squarecb_configs = [config for config in configs if config.policy == "squarecb"]
    if not squarecb_configs:
        return configs
    if any(config.gamma is None and config.matched_epsilon is None for config in squarecb_configs):
        raise ValueError("SquareCB configs require gamma or matched_epsilon")
    sampled_rows = rows[
        np.linspace(0, len(rows) - 1, min(calibration_rows, len(rows)), dtype=np.int64)
    ]
    score_batches = []
    for start in range(0, len(sampled_rows), prediction_batch_size):
        batch_rows = sampled_rows[start : start + prediction_batch_size]
        score_batches.append(
            model.predict(candidate_features(data, batch_rows)).reshape(len(batch_rows), -1)
        )
    scores = np.concatenate(score_batches).astype(np.float64, copy=False)
    best_action = np.argmax(scores, axis=1).astype(np.int64, copy=False)
    score_gaps = scores.max(axis=1, keepdims=True) - scores
    n_actions = scores.shape[1]
    calibrated: list[PolicyConfig] = []
    for config in configs:
        if config.policy != "squarecb":
            calibrated.append(config)
            continue
        if config.gamma is not None:
            calibrated.append(config)
            continue
        assert config.matched_epsilon is not None
        target_rate = config.matched_epsilon * (1 - 1 / n_actions)
        gamma = _calibrate_squarecb_gamma(score_gaps, best_action, target_rate)
        calibrated.append(replace(config, gamma=gamma))
    return tuple(calibrated)


def _comparison_baseline(
    config: PolicyConfig,
    epsilon_configs: dict[float, PolicyConfig],
    diagnostics: dict[str, dict[str, object]],
) -> PolicyConfig:
    """Choose the epsilon baseline for a policy comparison.

    Explicit ``matched_epsilon`` values are retained for the original
    calibrated sweep.  Fixed SquareCB gamma values use the nearest measured
    effective exploration rate instead of assuming that gamma transfers
    between datasets.
    """
    if config.matched_epsilon is not None:
        return epsilon_configs[config.matched_epsilon]
    if config.policy != "squarecb":
        raise ValueError("only SquareCB configs can select a comparison baseline")
    target_rate = float(diagnostics[config.name]["effective_exploration_rate"])
    return min(
        epsilon_configs.values(),
        key=lambda baseline: abs(
            target_rate - float(diagnostics[baseline.name]["effective_exploration_rate"])
        ),
    )


def _train_model(features: npt.NDArray[np.float32], reward: FloatArray, seed: int) -> lgb.Booster:
    categorical_features = [0, 1, 2, 3, 5, 6, 9, 10, 11]
    dataset = lgb.Dataset(
        features,
        label=reward,
        categorical_feature=categorical_features,
        free_raw_data=True,
    )
    return lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "verbosity": -1,
            "num_threads": 12,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
        },
        dataset,
        num_boost_round=120,
    )


def _reward_model_metrics(reward: FloatArray, prediction: FloatArray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score

    clipped = np.clip(prediction, 1e-8, 1 - 1e-8)
    log_loss = -np.mean(reward * np.log(clipped) + (1 - reward) * np.log(1 - clipped))
    order = np.argsort(prediction, kind="stable")
    calibration_error = 0.0
    for rows in np.array_split(order, 10):
        calibration_error += (
            len(rows) / len(reward) * abs(float(prediction[rows].mean() - reward[rows].mean()))
        )
    return {
        "average_precision": float(average_precision_score(reward, prediction)),
        "brier_score": float(np.mean(np.square(prediction - reward))),
        "log_loss": float(log_loss),
        "mean_prediction": float(prediction.mean()),
        "mean_reward": float(reward.mean()),
        "expected_calibration_error": calibration_error,
    }


def _weight_diagnostics(inputs: OpeInputs) -> dict[str, float]:
    weights = inputs.importance_weight
    squared_sum = float(np.square(weights).sum())
    ess = 0.0 if squared_sum == 0 else float(weights.sum() ** 2 / squared_sum)
    return {
        "weight_mean": float(weights.mean()),
        "weight_p95": float(np.percentile(weights, 95)),
        "weight_p99": float(np.percentile(weights, 99)),
        "max_importance_weight": float(weights.max()),
        "effective_sample_size": ess,
        "effective_sample_size_ratio": ess / len(weights),
    }


def _weighted_reward(
    weights: FloatArray, reward: FloatArray, mask: npt.NDArray[np.bool_]
) -> float | None:
    denominator = float(weights[mask].sum())
    if denominator == 0:
        return None
    return float(np.dot(weights[mask], reward[mask]) / denominator)


def _action_space_breakdown(
    action_space_size: IntArray,
    target_exploration: FloatArray,
    logged_exploration: npt.NDArray[np.bool_],
    weights: FloatArray,
    reward: FloatArray,
) -> dict[str, dict[str, float | int | None]]:
    """Summarize exploration by the number of actions available per context.

    Open Bandit Dataset has a fixed action space, so its report contains one
    bucket.  The optional ``ContextualData.action_space_size`` field allows a
    payment-style dynamic action adapter to provide multiple buckets later
    without changing the policy scoring API.
    """
    arrays = (action_space_size, target_exploration, logged_exploration, weights, reward)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("action-space breakdown inputs must be one-dimensional")
    if len({len(array) for array in arrays}) != 1 or len(reward) == 0:
        raise ValueError("action-space breakdown inputs must be non-empty and equal in length")
    if np.any(action_space_size < 1):
        raise ValueError("action-space sizes must be positive")

    breakdown: dict[str, dict[str, float | int | None]] = {}
    for size in np.unique(action_space_size):
        rows = action_space_size == size
        explored = rows & logged_exploration
        exploited = rows & ~logged_exploration
        breakdown[str(int(size))] = {
            "rows": int(rows.sum()),
            "target_effective_exploration_rate": float(target_exploration[rows].mean()),
            "logged_non_greedy_rate": float(logged_exploration[rows].mean()),
            "exploration_reward_snips": _weighted_reward(weights, reward, explored),
            "exploitation_reward_snips": _weighted_reward(weights, reward, exploited),
        }
    return breakdown


def _score_policies(
    model: lgb.Booster,
    data: ContextualData,
    rows: IntArray,
    configs: tuple[PolicyConfig, ...],
    principal_distribution: FloatArray,
    *,
    prediction_batch_size: int,
) -> tuple[
    OpeInputs,
    dict[str, OpeInputs],
    dict[str, dict[str, object]],
    dict[str, float],
]:
    from bandit_engine.ope import OpeInputs

    n_rows = len(rows)
    reward = data.reward[rows]
    behavior_propensity = data.behavior_propensity[rows]
    q_logged = np.empty(n_rows, dtype=np.float64)
    propensities = {
        "principal": np.empty(n_rows, dtype=np.float64),
        **{config.name: np.empty(n_rows, dtype=np.float64) for config in configs},
    }
    q_values = {name: np.empty(n_rows, dtype=np.float64) for name in propensities}
    oracle_best = np.empty(n_rows, dtype=np.int64)
    target_exploration = {config.name: np.empty(n_rows, dtype=np.float64) for config in configs}
    n_actions = data.item_features.shape[0]
    action_space_size = (
        data.action_space_size[rows]
        if data.action_space_size is not None
        else np.full(n_rows, n_actions, dtype=np.int64)
    )
    diagnostics = {
        config.name: {
            "minimum_action_probability": 1.0,
            "entropy_sum": 0.0,
            "exploration_probability_sum": 0.0,
            "action_probability_sum": np.zeros(n_actions, dtype=np.float64),
        }
        for config in configs
    }

    for start in range(0, n_rows, prediction_batch_size):
        stop = min(start + prediction_batch_size, n_rows)
        batch_rows = rows[start:stop]
        local = np.arange(stop - start)
        scores = model.predict(candidate_features(data, batch_rows)).reshape(len(batch_rows), -1)
        q_logged[start:stop] = model.predict(observed_features(data, batch_rows))
        logged_action = data.action[batch_rows]
        best_action = np.argmax(scores, axis=1)
        oracle_best[start:stop] = best_action

        principal = principal_distribution[:, data.position[batch_rows]].T
        propensities["principal"][start:stop] = principal[local, logged_action]
        q_values["principal"][start:stop] = np.sum(principal * scores, axis=1)

        for config in configs:
            distribution = policy_distribution(scores, config)
            propensities[config.name][start:stop] = distribution[local, logged_action]
            q_values[config.name][start:stop] = np.sum(distribution * scores, axis=1)
            diagnostics[config.name]["minimum_action_probability"] = min(
                diagnostics[config.name]["minimum_action_probability"],
                float(distribution.min()),
            )
            positive = distribution > 0
            diagnostics[config.name]["entropy_sum"] += float(
                -np.sum(distribution[positive] * np.log(distribution[positive]))
            )
            target_exploration[config.name][start:stop] = 1.0 - distribution[local, best_action]
            diagnostics[config.name]["exploration_probability_sum"] += float(
                target_exploration[config.name][start:stop].sum()
            )
            diagnostics[config.name]["action_probability_sum"] += distribution.sum(axis=0)

    def inputs_for(name: str) -> OpeInputs:
        return OpeInputs(
            reward=reward,
            behavior_propensity=behavior_propensity,
            evaluation_propensity=propensities[name],
            q_logged=q_logged,
            q_evaluation=q_values[name],
        )

    candidate_inputs = {config.name: inputs_for(config.name) for config in configs}
    for config in configs:
        policy_diagnostics = diagnostics[config.name]
        action_distribution = policy_diagnostics.pop("action_probability_sum") / n_rows
        sorted_probability = np.sort(action_distribution)
        indices = np.arange(1, n_actions + 1)
        gini = np.sum((2 * indices - n_actions - 1) * sorted_probability) / n_actions
        inputs = candidate_inputs[config.name]
        weights = inputs.importance_weight
        exploitation = data.action[rows] == oracle_best

        policy_diagnostics["mean_action_entropy"] = (
            float(policy_diagnostics.pop("entropy_sum")) / n_rows
        )
        policy_diagnostics["effective_exploration_rate"] = (
            float(policy_diagnostics.pop("exploration_probability_sum")) / n_rows
        )
        policy_diagnostics["exploitation_reward_snips"] = _weighted_reward(
            weights, reward, exploitation
        )
        policy_diagnostics["exploration_reward_snips"] = _weighted_reward(
            weights, reward, ~exploitation
        )
        policy_diagnostics["action_space_breakdown"] = _action_space_breakdown(
            action_space_size,
            target_exploration[config.name],
            ~exploitation,
            weights,
            reward,
        )
        policy_diagnostics["action_probability_gini"] = float(gini)
        policy_diagnostics["effective_number_of_actions"] = float(
            np.exp(-np.sum(action_distribution * np.log(np.clip(action_distribution, 1e-15, 1.0))))
        )
    return (
        inputs_for("principal"),
        candidate_inputs,
        diagnostics,
        _reward_model_metrics(reward, q_logged),
    )


def _estimator_intervals(inputs: OpeInputs, confidence: float) -> dict[str, dict[str, float]]:
    from bandit_engine.confidence import (
        direct_method_confidence_interval,
        doubly_robust_confidence_interval,
        ips_confidence_interval,
        snips_confidence_interval,
    )

    return {
        "dm": direct_method_confidence_interval(inputs, confidence).as_dict(),
        "ips": ips_confidence_interval(inputs, confidence).as_dict(),
        "snips": snips_confidence_interval(inputs, confidence).as_dict(),
        "dr": doubly_robust_confidence_interval(inputs, confidence).as_dict(),
    }


def _evaluate_policy(
    config: PolicyConfig,
    inputs: OpeInputs,
    principal_inputs: OpeInputs,
    diagnostics: dict[str, float],
    *,
    confidence: float,
    minimum_effect: float,
) -> dict[str, object]:
    from bandit_engine.confidence import paired_policy_difference_interval
    from bandit_engine.ope import estimate_policy_values

    estimates = estimate_policy_values(inputs)
    versus_principal = {
        estimator: paired_policy_difference_interval(
            inputs, principal_inputs, estimator=estimator, confidence=confidence
        ).as_dict()
        for estimator in ("ips", "snips", "dr")
    }
    weight_diagnostics = _weight_diagnostics(inputs)
    primary_agreement = abs(estimates["ips"] - estimates["snips"]) / max(
        abs((estimates["ips"] + estimates["snips"]) / 2), 1e-12
    )
    support_ok = (
        weight_diagnostics["effective_sample_size"] >= max(2_000, 0.01 * len(inputs.reward))
        and 0.8 <= weight_diagnostics["weight_mean"] <= 1.2
    )
    passes_primary_gate = (
        primary_agreement <= 0.1 and diagnostics["minimum_action_probability"] > 0 and support_ok
    )
    return {
        "name": config.name,
        "role": "baseline" if config.policy == "epsilon-greedy" else "challenger",
        "policy": config.policy,
        "epsilon": config.epsilon,
        "gamma": config.gamma,
        "matched_epsilon": config.matched_epsilon,
        "estimates": estimates,
        "confidence_intervals": _estimator_intervals(inputs, confidence),
        "versus_principal": versus_principal,
        "primary_estimator_relative_disagreement": primary_agreement,
        **weight_diagnostics,
        **diagnostics,
        "passes_primary_gate": passes_primary_gate,
        "selection_score": min(
            versus_principal["ips"]["lower"], versus_principal["snips"]["lower"]
        ),
    }


def _temporal_drift_diagnostics(
    selection_metrics: dict[str, float],
    final_metrics: dict[str, float],
    *,
    maximum_reward_rate_shift: float,
    maximum_prediction_bias: float,
) -> dict[str, object]:
    selection_reward = selection_metrics["mean_reward"]
    final_reward = final_metrics["mean_reward"]
    reward_rate_shift = abs(final_reward - selection_reward) / max(selection_reward, 1e-12)
    prediction_bias = abs(final_metrics["mean_prediction"] - final_reward) / max(
        final_reward, 1e-12
    )
    signals = []
    if reward_rate_shift > maximum_reward_rate_shift:
        signals.append("reward_rate_shift")
    if prediction_bias > maximum_prediction_bias:
        signals.append("reward_model_prediction_bias")
    return {
        "selection_to_final_reward_rate_relative_shift": reward_rate_shift,
        "final_reward_model_relative_prediction_bias": prediction_bias,
        "thresholds": {
            "maximum_reward_rate_shift": maximum_reward_rate_shift,
            "maximum_prediction_bias": maximum_prediction_bias,
        },
        "signals": signals,
        "detected": bool(signals),
    }


def _principal_safety_gate(
    principal_comparison: dict[str, dict[str, float]],
    time_block_comparison: dict[str, object],
    temporal_drift: dict[str, object],
    *,
    non_inferiority_margin: float,
    require_guarded_test_on_temporal_drift: bool,
) -> tuple[list[str], list[str], dict[str, object]]:
    """Classify principal safety evidence and temporal drift.

    The margin is an absolute reward-rate loss that must be chosen before looking at
    the final holdout. Conclusive non-inferiority permits a standard A/B test, evidence
    of harm rejects the challenger, and inconclusive evidence routes it to a guarded
    test rather than treating uncertainty as proof of harm.
    """
    if not np.isfinite(non_inferiority_margin) or non_inferiority_margin < 0:
        raise ValueError("principal non-inferiority margin must be finite and non-negative")

    threshold = -non_inferiority_margin
    block_intervals = time_block_comparison["intervals"]
    estimator_checks: dict[str, dict[str, float | bool]] = {}
    for estimator in ("ips", "snips"):
        iid_lower = float(principal_comparison[estimator]["lower"])
        iid_upper = float(principal_comparison[estimator]["upper"])
        time_block_lower = float(block_intervals[estimator]["lower"])
        time_block_upper = float(block_intervals[estimator]["upper"])
        iid_passed = iid_lower > threshold
        time_block_passed = time_block_lower > threshold
        estimator_checks[estimator] = {
            "iid_lower": iid_lower,
            "iid_upper": iid_upper,
            "time_block_lower": time_block_lower,
            "time_block_upper": time_block_upper,
            "iid_passed": iid_passed,
            "time_block_passed": time_block_passed,
            "passed": iid_passed and time_block_passed,
        }

    non_inferiority_passed = all(check["passed"] for check in estimator_checks.values())
    harm_detected = all(
        check["iid_upper"] < threshold and check["time_block_upper"] < threshold
        for check in estimator_checks.values()
    )
    principal_status = (
        "failed" if harm_detected else "passed" if non_inferiority_passed else "inconclusive"
    )
    blocking_reasons = ["principal_harm_detected"] if harm_detected else []
    warnings = (
        ["principal_non_inferiority_inconclusive"]
        if not harm_detected and not non_inferiority_passed
        else []
    )

    drift_detected = bool(temporal_drift["detected"])
    drift_requires_guarded_test = require_guarded_test_on_temporal_drift and drift_detected
    if drift_requires_guarded_test:
        warnings.append("temporal_drift_detected")

    return (
        blocking_reasons,
        warnings,
        {
            "principal_non_inferiority": {
                "margin": non_inferiority_margin,
                "threshold": threshold,
                "rule": "iid_and_time_block_lower_bounds_must_exceed_threshold",
                "estimators": estimator_checks,
                "status": principal_status,
                "passed": non_inferiority_passed,
                "harm_detected": harm_detected,
            },
            "temporal_drift": {
                "detected": drift_detected,
                "signals": list(temporal_drift["signals"]),
                "require_guarded_test_on_detection": require_guarded_test_on_temporal_drift,
                "requires_guarded_test": drift_requires_guarded_test,
            },
            "status": principal_status,
            "passed": not blocking_reasons and not warnings,
        },
    )


def _contemporaneous_bts_value(
    parquet_root: Path, campaign: str, start_time: int, end_time: int
) -> dict[str, float | int]:
    path = parquet_root / f"open_bandit_dataset/bts/{campaign}/{campaign}.parquet"
    timestamp = pl.col("timestamp").str.to_datetime(time_zone="UTC").cast(pl.Int64)
    result = (
        pl.scan_parquet(path)
        .filter(timestamp.is_between(start_time, end_time, closed="both"))
        .select(pl.len().alias("rows"), pl.col("click").mean().alias("value"))
        .collect()
        .row(0, named=True)
    )
    return {
        "rows": int(result["rows"]),
        "value": float(result["value"]),
        "start_time": start_time,
        "end_time": end_time,
    }


def benchmark_contextual_policies(
    parquet_root: Path,
    *,
    campaign: str = "all",
    configs: tuple[PolicyConfig, ...] | None = None,
    train_fraction: float = 0.6,
    selection_fraction: float = 0.2,
    minimum_effect: float = 0.0,
    n_simulations: int = 1_000_000,
    prediction_batch_size: int = 5_000,
    time_block_hours: int = 1,
    n_bootstrap: int = 2_000,
    maximum_reward_rate_shift: float = 0.1,
    maximum_prediction_bias: float = 0.1,
    principal_non_inferiority_margin: float = 0.0,
    require_guarded_test_on_temporal_drift: bool = True,
    seed: int = 12345,
    model_output: Path | None = None,
) -> dict[str, object]:
    from bandit_engine.confidence import (
        paired_policy_difference_interval,
        paired_policy_difference_time_block_interval,
    )
    from bandit_engine.ingest import sha256_file
    from bandit_engine.ope import ESTIMATOR_BACKEND, ESTIMATOR_ORDER, estimate_policy_values

    configs = default_policy_sweep() if configs is None else configs
    if not configs or len({config.name for config in configs}) != len(configs):
        raise ValueError("policy configs must be non-empty and uniquely named")
    if not np.isfinite(principal_non_inferiority_margin) or principal_non_inferiority_margin < 0:
        raise ValueError("principal non-inferiority margin must be finite and non-negative")
    data = load_contextual_data(parquet_root, campaign)
    random_data_path = parquet_root / f"open_bandit_dataset/random/{campaign}/{campaign}.parquet"
    item_context_path = parquet_root / f"open_bandit_dataset/random/{campaign}/item_context.parquet"
    bts_data_path = parquet_root / f"open_bandit_dataset/bts/{campaign}/{campaign}.parquet"
    data_provenance = {
        "random_data_sha256": sha256_file(random_data_path),
        "item_context_sha256": sha256_file(item_context_path),
        "bts_data_sha256": sha256_file(bts_data_path),
    }
    train_rows, selection_rows, final_rows = chronological_split(
        data.event_time,
        train_fraction=train_fraction,
        selection_fraction=selection_fraction,
    )
    alpha, beta = ZOZOTOWN_PRIORS[campaign]
    principal_distribution = bernoulli_ts_action_distribution(
        alpha, beta, n_simulations=n_simulations, seed=seed
    )

    selection_model = _train_model(
        observed_features(data, train_rows), data.reward[train_rows], seed
    )
    configs = _materialize_squarecb_configs(
        selection_model,
        data,
        selection_rows,
        configs,
        prediction_batch_size=prediction_batch_size,
    )
    epsilon_configs = {
        config.epsilon: config
        for config in configs
        if config.policy == "epsilon-greedy" and config.epsilon is not None
    }
    squarecb_configs = [config for config in configs if config.policy == "squarecb"]
    if not squarecb_configs or not epsilon_configs:
        raise ValueError("the policy sweep requires SquareCB and epsilon-greedy configs")
    (
        selection_principal,
        selection_candidates,
        selection_diagnostics,
        selection_model_metrics,
    ) = _score_policies(
        selection_model,
        data,
        selection_rows,
        configs,
        principal_distribution,
        prediction_batch_size=prediction_batch_size,
    )
    corrected_confidence = 1 - 0.05 / len(squarecb_configs)
    selection_results = [
        _evaluate_policy(
            config,
            selection_candidates[config.name],
            selection_principal,
            selection_diagnostics[config.name],
            confidence=corrected_confidence,
            minimum_effect=minimum_effect,
        )
        for config in configs
    ]
    selection_by_name = {result["name"]: result for result in selection_results}
    matched_exploration_pairs = []
    matched_baseline_names: dict[str, str] = {}
    for config in squarecb_configs:
        baseline = _comparison_baseline(config, epsilon_configs, selection_diagnostics)
        matched_baseline_names[config.name] = baseline.name
        comparison = {
            estimator: paired_policy_difference_interval(
                selection_candidates[config.name],
                selection_candidates[baseline.name],
                estimator=estimator,
                confidence=corrected_confidence,
            ).as_dict()
            for estimator in ("ips", "snips", "dr")
        }
        squarecb_rate = selection_diagnostics[config.name]["effective_exploration_rate"]
        epsilon_rate = selection_diagnostics[baseline.name]["effective_exploration_rate"]
        matched_exploration_pairs.append(
            {
                "target_epsilon": baseline.epsilon,
                "squarecb_policy": config.name,
                "epsilon_greedy_policy": baseline.name,
                "squarecb_gamma": config.gamma,
                "squarecb_effective_exploration_rate": squarecb_rate,
                "epsilon_greedy_effective_exploration_rate": epsilon_rate,
                "absolute_exploration_rate_gap": abs(squarecb_rate - epsilon_rate),
                "difference": comparison,
            }
        )
        result = selection_by_name[config.name]
        result["versus_matched_epsilon_greedy"] = comparison
        result["passes_matched_baseline_gate"] = (
            comparison["ips"]["lower"] > minimum_effect
            and comparison["snips"]["lower"] > minimum_effect
        )
        result["passes_primary_gate"] = bool(
            result["passes_primary_gate"] and result["passes_matched_baseline_gate"]
        )
        result["selection_score"] = min(
            comparison["ips"]["lower"],
            comparison["snips"]["lower"],
        )
    for config in configs:
        if config.policy == "epsilon-greedy":
            selection_by_name[config.name]["passes_primary_gate"] = False
    eligible = [
        selection_by_name[config.name]
        for config in squarecb_configs
        if selection_by_name[config.name]["passes_primary_gate"]
    ]
    selected_result = max(eligible, key=lambda result: result["selection_score"], default=None)
    selected_config = (
        next(config for config in configs if config.name == selected_result["name"])
        if selected_result is not None
        else max(
            squarecb_configs,
            key=lambda config: next(
                result["selection_score"]
                for result in selection_results
                if result["name"] == config.name
            ),
        )
    )
    matched_epsilon_config = next(
        config for config in configs if config.name == matched_baseline_names[selected_config.name]
    )

    final_train_rows = np.concatenate([train_rows, selection_rows])
    final_model = _train_model(
        observed_features(data, final_train_rows), data.reward[final_train_rows], seed
    )
    final_configs = _materialize_squarecb_configs(
        final_model,
        data,
        final_train_rows,
        (selected_config, matched_epsilon_config),
        prediction_batch_size=prediction_batch_size,
    )
    selected_config = next(config for config in final_configs if config.policy == "squarecb")
    (
        final_principal,
        final_candidates,
        final_diagnostics,
        final_model_metrics,
    ) = _score_policies(
        final_model,
        data,
        final_rows,
        final_configs,
        principal_distribution,
        prediction_batch_size=prediction_batch_size,
    )
    final_result = _evaluate_policy(
        selected_config,
        final_candidates[selected_config.name],
        final_principal,
        final_diagnostics[selected_config.name],
        confidence=0.95,
        minimum_effect=minimum_effect,
    )
    final_matched_comparison = {
        estimator: paired_policy_difference_interval(
            final_candidates[selected_config.name],
            final_candidates[matched_epsilon_config.name],
            estimator=estimator,
            confidence=0.95,
        ).as_dict()
        for estimator in ("ips", "snips", "dr")
    }
    final_result["versus_matched_epsilon_greedy"] = final_matched_comparison
    final_result["matched_epsilon_greedy"] = {
        "name": matched_epsilon_config.name,
        "estimates": estimate_policy_values(final_candidates[matched_epsilon_config.name]),
        **final_diagnostics[matched_epsilon_config.name],
    }
    final_start_time = int(data.event_time[final_rows].min())
    final_end_time = int(data.event_time[final_rows].max())
    bts_reference = _contemporaneous_bts_value(
        parquet_root, campaign, final_start_time, final_end_time
    )
    principal_estimates = estimate_policy_values(final_principal)
    principal_intervals = _estimator_intervals(final_principal, 0.95)
    principal_is_calibrated = all(
        principal_intervals[estimator]["lower"]
        <= bts_reference["value"]
        <= principal_intervals[estimator]["upper"]
        for estimator in ("ips", "snips")
    )

    def time_block_comparison(baseline: OpeInputs) -> dict[str, object]:
        intervals: dict[str, object] = {}
        block_count = 0
        for estimator in ("ips", "snips"):
            interval, block_count = paired_policy_difference_time_block_interval(
                final_candidates[selected_config.name],
                baseline,
                data.event_time[final_rows],
                estimator=estimator,
                block_hours=time_block_hours,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            intervals[estimator] = interval.as_dict()
        return {
            "block_hours": time_block_hours,
            "blocks": block_count,
            "bootstrap_samples": n_bootstrap,
            "confidence": 0.95,
            "intervals": intervals,
        }

    time_block_bootstrap = {
        "versus_matched_epsilon_greedy": time_block_comparison(
            final_candidates[matched_epsilon_config.name]
        ),
        "versus_principal": time_block_comparison(final_principal),
    }
    final_result["time_block_bootstrap"] = time_block_bootstrap
    temporal_drift = _temporal_drift_diagnostics(
        selection_model_metrics,
        final_model_metrics,
        maximum_reward_rate_shift=maximum_reward_rate_shift,
        maximum_prediction_bias=maximum_prediction_bias,
    )
    principal_blocking_reasons, decision_warnings, principal_safety_gate = _principal_safety_gate(
        final_result["versus_principal"],
        time_block_bootstrap["versus_principal"],
        temporal_drift,
        non_inferiority_margin=principal_non_inferiority_margin,
        require_guarded_test_on_temporal_drift=require_guarded_test_on_temporal_drift,
    )

    decision_reasons: list[str] = []
    if selected_result is None:
        decision_reasons.append("no_policy_passed_selection")
    for comparison in ("versus_matched_epsilon_greedy",):
        for estimator in ("ips", "snips"):
            if final_result[comparison][estimator]["lower"] <= minimum_effect:
                decision_reasons.append(
                    f"final_{estimator}_not_better_{comparison.removeprefix('versus_')}"
                )
            if time_block_bootstrap[comparison]["intervals"][estimator]["lower"] <= minimum_effect:
                decision_reasons.append(
                    f"time_block_{estimator}_not_better_{comparison.removeprefix('versus_')}"
                )
    decision_reasons.extend(principal_blocking_reasons)
    if final_result["minimum_action_probability"] <= 0:
        decision_reasons.append("evaluation_policy_lacks_full_support")
    if final_result["effective_sample_size"] < max(2_000, 0.01 * len(final_rows)):
        decision_reasons.append("insufficient_effective_sample_size")
    if not 0.8 <= final_result["weight_mean"] <= 1.2:
        decision_reasons.append("importance_weight_mean_out_of_range")
    if final_result["primary_estimator_relative_disagreement"] > 0.1:
        decision_reasons.append("ips_snips_disagreement")
    if not principal_is_calibrated:
        decision_reasons.append("principal_ope_not_calibrated_to_on_policy_reference")
    if decision_reasons:
        decision = "reject"
    elif decision_warnings:
        decision = "recommend_guarded_online_ab"
        decision_reasons.append("passed_guarded_online_ab_gate")
    else:
        decision = "recommend_online_ab"
        decision_reasons.append("passed_offline_launch_gate")
    recommend_online_ab = decision != "reject"

    matched_baseline_passed = all(
        final_result["versus_matched_epsilon_greedy"][estimator]["lower"] > minimum_effect
        and time_block_bootstrap["versus_matched_epsilon_greedy"]["intervals"][estimator]["lower"]
        > minimum_effect
        for estimator in ("ips", "snips")
    )
    launch_gate = {
        "rule": "reject_on_blocking_failure_guard_on_uncertainty",
        "mode": decision,
        "matched_baseline_superiority": {
            "minimum_effect": minimum_effect,
            "passed": matched_baseline_passed,
        },
        **principal_safety_gate,
        "support_and_calibration": {
            "full_support": final_result["minimum_action_probability"] > 0,
            "sufficient_effective_sample_size": final_result["effective_sample_size"]
            >= max(2_000, 0.01 * len(final_rows)),
            "importance_weight_mean_in_range": 0.8 <= final_result["weight_mean"] <= 1.2,
            "primary_estimators_agree": final_result["primary_estimator_relative_disagreement"]
            <= 0.1,
            "principal_is_calibrated": principal_is_calibrated,
        },
        "strict_passed": decision == "recommend_online_ab",
        "passed": recommend_online_ab,
    }

    if model_output is not None:
        model_output.parent.mkdir(parents=True, exist_ok=True)
        final_model.save_model(model_output)
        metadata = {
            "model_bundle_schema_version": 2,
            "campaign": campaign,
            "decision": decision,
            "decision_reasons": decision_reasons,
            "decision_warnings": decision_warnings,
            "launch_gate": launch_gate,
            "selected_on_selection": selected_result is not None,
            "policy": {
                "name": selected_config.name,
                "type": selected_config.policy,
                "epsilon": selected_config.epsilon,
                "gamma": selected_config.gamma,
                "matched_epsilon": selected_config.matched_epsilon,
            },
            "training_rows": len(final_train_rows),
            "final_test_rows": len(final_rows),
            "training_end_time": int(data.event_time[final_train_rows].max()),
            "seed": seed,
            "feature_schema": [
                "user_feature_0",
                "user_feature_1",
                "user_feature_2",
                "user_feature_3",
                "hour",
                "action",
                "position",
                "user_item_affinity",
                "item_feature_0",
                "item_feature_1",
                "item_feature_2",
                "item_feature_3",
            ],
            "categorical_feature_indices": [0, 1, 2, 3, 5, 6, 9, 10, 11],
            "user_category_mappings": data.user_category_mappings,
            "n_actions": len(data.item_features),
            "training_data_sha256": data_provenance["random_data_sha256"],
            "item_context_sha256": data_provenance["item_context_sha256"],
            "model_sha256": sha256_file(model_output),
        }
        model_output.with_suffix(".metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )

    return {
        "campaign": campaign,
        "rows": len(data.reward),
        "data_provenance": data_provenance,
        "methodology": "chronological-train-selection-final-test",
        "estimator_backend": ESTIMATOR_BACKEND,
        "estimator_order": list(ESTIMATOR_ORDER),
        "primary_estimators": ["ips", "snips"],
        "splits": {
            "train_rows": len(train_rows),
            "selection_rows": len(selection_rows),
            "final_test_rows": len(final_rows),
            "final_test_start_time": int(data.event_time[final_rows].min()),
            "final_test_end_time": int(data.event_time[final_rows].max()),
        },
        "selection": {
            "confidence_after_bonferroni": corrected_confidence,
            "reward_model_metrics": selection_model_metrics,
            "principal_estimates": estimate_policy_values(selection_principal),
            "policies": selection_results,
            "matched_exploration_pairs": matched_exploration_pairs,
            "selected_policy": selected_config.name if selected_result is not None else None,
        },
        "final_test": {
            "reward_model_metrics": final_model_metrics,
            "bts_on_policy_reference": bts_reference,
            "principal_estimates": principal_estimates,
            "principal_confidence_intervals": principal_intervals,
            "principal_weight_diagnostics": _weight_diagnostics(final_principal),
            "principal_is_calibrated": principal_is_calibrated,
            "challenger": final_result,
            "temporal_drift": temporal_drift,
        },
        "decision_reasons": decision_reasons,
        "decision_warnings": decision_warnings,
        "launch_gate": launch_gate,
        "recommend_online_ab": recommend_online_ab,
        "decision": decision,
    }
