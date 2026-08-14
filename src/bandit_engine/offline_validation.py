from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from bandit_engine.confidence import (
    direct_method_confidence_interval,
    doubly_robust_confidence_interval,
    independent_mean_difference_interval,
    ips_confidence_interval,
    mean_confidence_interval,
    snips_confidence_interval,
)
from bandit_engine.ope import (
    ESTIMATOR_BACKEND,
    ESTIMATOR_ORDER,
    OpeInputs,
    effective_sample_size,
    estimate_policy_values,
)
from bandit_engine.policies import ZOZOTOWN_PRIORS, bernoulli_ts_action_distribution
from bandit_engine.reward_model import cross_fitted_action_position_means


def validate_random_to_bts(
    parquet_root: Path,
    *,
    campaign: str = "all",
    n_simulations: int = 100_000,
    seed: int = 12345,
) -> dict[str, object]:
    if campaign not in ZOZOTOWN_PRIORS:
        raise ValueError(f"Unknown campaign: {campaign}")
    random_path = parquet_root / f"open_bandit_dataset/random/{campaign}/{campaign}.parquet"
    bts_path = parquet_root / f"open_bandit_dataset/bts/{campaign}/{campaign}.parquet"
    alpha, beta = ZOZOTOWN_PRIORS[campaign]
    action_distribution = bernoulli_ts_action_distribution(
        alpha,
        beta,
        n_simulations=n_simulations,
        seed=seed,
    )

    logged = pl.read_parquet(
        random_path,
        columns=["item_id", "position", "click", "propensity_score"],
    )
    action = logged["item_id"].to_numpy().astype(np.int64, copy=False)
    position = logged["position"].to_numpy().astype(np.int64, copy=False) - 1
    evaluation_propensity = action_distribution[action, position]
    reward = logged["click"].to_numpy().astype(np.float64, copy=False)
    behavior_propensity = logged["propensity_score"].to_numpy()
    q_logged, q_evaluation = cross_fitted_action_position_means(
        action,
        position,
        reward,
        action_distribution,
        seed=seed,
    )
    inputs = OpeInputs(
        reward=reward,
        behavior_propensity=behavior_propensity,
        evaluation_propensity=evaluation_propensity,
        q_logged=q_logged,
        q_evaluation=q_evaluation,
    )

    bts_reward = (
        pl.read_parquet(bts_path, columns=["click"])["click"]
        .to_numpy()
        .astype(np.float64, copy=False)
    )
    random_reward = inputs.reward
    random_value = float(random_reward.mean())
    bts_value = float(bts_reward.mean())
    estimates = estimate_policy_values(inputs)
    dm_value = estimates["dm"]
    ips_value = estimates["ips"]
    snips_value = estimates["snips"]
    dr_value = estimates["dr"]
    random_ci = mean_confidence_interval(random_reward)
    bts_ci = mean_confidence_interval(bts_reward)
    ips_ci = ips_confidence_interval(inputs)
    snips_ci = snips_confidence_interval(inputs)
    dm_ci = direct_method_confidence_interval(inputs)
    dr_ci = doubly_robust_confidence_interval(inputs)
    ab_difference_ci = independent_mean_difference_interval(bts_reward, random_reward)
    return {
        "campaign": campaign,
        "rows": len(logged),
        "n_simulations": n_simulations,
        "estimator_backend": ESTIMATOR_BACKEND,
        "estimator_order": list(ESTIMATOR_ORDER),
        "random_on_policy": random_value,
        "bts_on_policy_ground_truth": bts_value,
        "dm": dm_value,
        "ips": ips_value,
        "snips": snips_value,
        "dr": dr_value,
        "ips_relative_to_random": ips_value / random_value,
        "dm_relative_error_to_bts": abs(dm_value - bts_value) / bts_value,
        "ips_relative_error_to_bts": abs(ips_value - bts_value) / bts_value,
        "snips_relative_error_to_bts": abs(snips_value - bts_value) / bts_value,
        "dr_relative_error_to_bts": abs(dr_value - bts_value) / bts_value,
        "effective_sample_size": effective_sample_size(inputs),
        "max_importance_weight": float(inputs.importance_weight.max()),
        "random_ci": random_ci.as_dict(),
        "bts_ci": bts_ci.as_dict(),
        "dm_ci": dm_ci.as_dict(),
        "ips_ci": ips_ci.as_dict(),
        "snips_ci": snips_ci.as_dict(),
        "dr_ci": dr_ci.as_dict(),
        "ab_absolute_uplift_ci": ab_difference_ci.as_dict(),
        "ab_relative_uplift": bts_value / random_value - 1,
        "ips_relative_uplift": ips_value / random_value - 1,
        "dr_relative_uplift": dr_value / random_value - 1,
        "ips_ci_overlaps_bts_ci": not (ips_ci.upper < bts_ci.lower or bts_ci.upper < ips_ci.lower),
        "dr_ci_overlaps_bts_ci": not (dr_ci.upper < bts_ci.lower or bts_ci.upper < dr_ci.lower),
    }


def benchmark_campaigns(
    parquet_root: Path,
    *,
    n_simulations: int = 100_000,
    seed: int = 12345,
) -> list[dict[str, object]]:
    return [
        validate_random_to_bts(
            parquet_root,
            campaign=campaign,
            n_simulations=n_simulations,
            seed=seed,
        )
        for campaign in ZOZOTOWN_PRIORS
    ]


def summarize_estimator_benchmark(
    campaign_results: list[dict[str, object]],
) -> dict[str, object]:
    if len(campaign_results) < 2:
        raise ValueError("at least two campaigns are required")
    ground_truth = np.array(
        [result["bts_on_policy_ground_truth"] for result in campaign_results],
        dtype=np.float64,
    )
    estimators: dict[str, dict[str, float]] = {}
    for estimator in ESTIMATOR_ORDER:
        estimates = np.array([result[estimator] for result in campaign_results], dtype=np.float64)
        errors = estimates - ground_truth
        estimators[estimator] = {
            "pearson_correlation": float(np.corrcoef(estimates, ground_truth)[0, 1]),
            "rmse": float(np.sqrt(np.mean(np.square(errors)))),
            "mean_absolute_relative_error": float(np.mean(np.abs(errors) / ground_truth)),
        }
    ranking = sorted(
        ESTIMATOR_ORDER,
        key=lambda estimator: estimators[estimator]["mean_absolute_relative_error"],
    )
    return {
        "campaigns": [result["campaign"] for result in campaign_results],
        "evaluation_views": len(campaign_results),
        "statistically_independent": False,
        "estimator_backend": ESTIMATOR_BACKEND,
        "metrics": estimators,
        "descriptive_ranking_by_mean_absolute_relative_error": ranking,
        "limitation": (
            "The all campaign overlaps the men and women subgroups. These three views are "
            "not independent, and their correlations and ranking are descriptive only."
        ),
    }


def importance_sampling_stability(
    parquet_root: Path,
    *,
    campaign: str = "all",
    sample_sizes: tuple[int, ...] = (50_000, 100_000, 250_000, 500_000, 1_000_000),
    repeats: int = 10,
    n_simulations: int = 1_000_000,
    seed: int = 12345,
) -> dict[str, object]:
    from bandit_engine.ope import ips, snips

    if repeats < 2:
        raise ValueError("repeats must be at least two")
    random_path = parquet_root / f"open_bandit_dataset/random/{campaign}/{campaign}.parquet"
    bts_path = parquet_root / f"open_bandit_dataset/bts/{campaign}/{campaign}.parquet"
    logged = pl.read_parquet(
        random_path,
        columns=["item_id", "position", "click", "propensity_score"],
    )
    n_rows = len(logged)
    if any(size <= 0 or size > n_rows for size in sample_sizes):
        raise ValueError("sample sizes must be positive and no larger than the campaign")
    alpha, beta = ZOZOTOWN_PRIORS[campaign]
    action_distribution = bernoulli_ts_action_distribution(
        alpha, beta, n_simulations=n_simulations, seed=seed
    )
    action = logged["item_id"].to_numpy().astype(np.int64, copy=False)
    position = logged["position"].to_numpy().astype(np.int64, copy=False) - 1
    reward = logged["click"].to_numpy().astype(np.float64, copy=False)
    behavior_propensity = logged["propensity_score"].to_numpy()
    evaluation_propensity = action_distribution[action, position]
    ground_truth = float(pl.scan_parquet(bts_path).select(pl.col("click").mean()).collect().item())
    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []
    for sample_size in sample_sizes:
        ips_values = []
        snips_values = []
        for _ in range(repeats):
            rows = rng.choice(n_rows, size=sample_size, replace=False)
            inputs = OpeInputs(
                reward=reward[rows],
                behavior_propensity=behavior_propensity[rows],
                evaluation_propensity=evaluation_propensity[rows],
            )
            ips_values.append(ips(inputs))
            snips_values.append(snips(inputs))
        results.append(
            {
                "sample_size": sample_size,
                "repeats": repeats,
                "ips_mean": float(np.mean(ips_values)),
                "ips_standard_deviation": float(np.std(ips_values, ddof=1)),
                "ips_mean_relative_error": float(
                    abs(np.mean(ips_values) - ground_truth) / ground_truth
                ),
                "snips_mean": float(np.mean(snips_values)),
                "snips_standard_deviation": float(np.std(snips_values, ddof=1)),
                "snips_mean_relative_error": float(
                    abs(np.mean(snips_values) - ground_truth) / ground_truth
                ),
            }
        )
    return {
        "campaign": campaign,
        "ground_truth": ground_truth,
        "sampling": "uniform-without-replacement",
        "estimator_backend": ESTIMATOR_BACKEND,
        "results": results,
    }
