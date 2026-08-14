from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from obp.ope import (
    DirectMethod,
    DoublyRobust,
    InverseProbabilityWeighting,
    SelfNormalizedInverseProbabilityWeighting,
)

FloatArray = npt.NDArray[np.float64]
ESTIMATOR_BACKEND = "obp-0.5.7"
ESTIMATOR_ORDER = ("dm", "ips", "snips", "dr")


@dataclass(frozen=True)
class OpeInputs:
    reward: FloatArray
    behavior_propensity: FloatArray
    evaluation_propensity: FloatArray
    q_logged: FloatArray | None = None
    q_evaluation: FloatArray | None = None

    def validated(self) -> OpeInputs:
        arrays = [self.reward, self.behavior_propensity, self.evaluation_propensity]
        if any(array.ndim != 1 for array in arrays):
            raise ValueError("reward and propensities must be one-dimensional")
        if len({len(array) for array in arrays}) != 1 or len(self.reward) == 0:
            raise ValueError("inputs must be non-empty and have equal length")
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("inputs must contain only finite values")
        if np.any(self.behavior_propensity <= 0):
            raise ValueError("behavior propensity must be strictly positive")
        if np.any((self.behavior_propensity > 1) | (self.evaluation_propensity < 0)):
            raise ValueError("propensities must be probabilities")
        if np.any(self.evaluation_propensity > 1):
            raise ValueError("propensities must be probabilities")

        for estimate in (self.q_logged, self.q_evaluation):
            if estimate is not None:
                if estimate.ndim != 1 or len(estimate) != len(self.reward):
                    raise ValueError("reward-model estimates must match reward shape")
                if not np.all(np.isfinite(estimate)):
                    raise ValueError("reward-model estimates must be finite")
        return self

    @property
    def importance_weight(self) -> FloatArray:
        return self.evaluation_propensity / self.behavior_propensity


@dataclass(frozen=True)
class _ObpArrays:
    reward: FloatArray
    action: npt.NDArray[np.int64]
    position: npt.NDArray[np.int64]
    action_dist: npt.NDArray[np.float64]
    pscore: FloatArray
    estimated_rewards: npt.NDArray[np.float64] | None


def _to_obp_arrays(inputs: OpeInputs, *, require_reward_model: bool) -> _ObpArrays:
    """Represent each event as logged-action vs all-other-actions for OBP.

    Fixed-policy OPE only needs the evaluation probability and predicted reward
    attached to the logged action plus the policy-averaged predicted reward. The
    two-action representation preserves those values without materializing the
    full (rounds, actions, positions) tensor expected by OBP.
    """
    data = inputs.validated()
    if require_reward_model and (data.q_logged is None or data.q_evaluation is None):
        raise ValueError("q_logged and q_evaluation are required for DM and DR")

    n_rounds = len(data.reward)
    action_dist = np.empty((n_rounds, 2, 1), dtype=np.float64)
    logged_probability = data.evaluation_propensity
    action_dist[:, 0, 0] = logged_probability
    action_dist[:, 1, 0] = 1.0 - logged_probability

    estimated_rewards = None
    if data.q_logged is not None and data.q_evaluation is not None:
        estimated_rewards = np.empty_like(action_dist)
        estimated_rewards[:, 0, 0] = data.q_logged
        other_probability = 1.0 - logged_probability
        has_other_support = other_probability > np.finfo(np.float64).eps
        estimated_rewards[:, 1, 0] = data.q_logged
        estimated_rewards[has_other_support, 1, 0] = (
            data.q_evaluation[has_other_support]
            - logged_probability[has_other_support] * data.q_logged[has_other_support]
        ) / other_probability[has_other_support]

    return _ObpArrays(
        reward=data.reward,
        action=np.zeros(n_rounds, dtype=np.int64),
        position=np.zeros(n_rounds, dtype=np.int64),
        action_dist=action_dist,
        pscore=data.behavior_propensity,
        estimated_rewards=estimated_rewards,
    )


def estimate_policy_values(inputs: OpeInputs) -> dict[str, float]:
    """Run OBP estimators in the same sequence presented by Adyen."""
    arrays = _to_obp_arrays(inputs, require_reward_model=True)
    assert arrays.estimated_rewards is not None
    common = {
        "reward": arrays.reward,
        "action": arrays.action,
        "action_dist": arrays.action_dist,
        "position": arrays.position,
        "pscore": arrays.pscore,
    }
    return {
        "dm": float(
            DirectMethod().estimate_policy_value(
                action_dist=arrays.action_dist,
                estimated_rewards_by_reg_model=arrays.estimated_rewards,
                position=arrays.position,
            )
        ),
        "ips": float(InverseProbabilityWeighting().estimate_policy_value(**common)),
        "snips": float(SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(**common)),
        "dr": float(
            DoublyRobust().estimate_policy_value(
                **common,
                estimated_rewards_by_reg_model=arrays.estimated_rewards,
            )
        ),
    }


def ips(inputs: OpeInputs) -> float:
    arrays = _to_obp_arrays(inputs, require_reward_model=False)
    return float(
        InverseProbabilityWeighting().estimate_policy_value(
            reward=arrays.reward,
            action=arrays.action,
            action_dist=arrays.action_dist,
            position=arrays.position,
            pscore=arrays.pscore,
        )
    )


def snips(inputs: OpeInputs) -> float:
    arrays = _to_obp_arrays(inputs, require_reward_model=False)
    if not np.any(arrays.action_dist[:, 0, 0] > 0):
        raise ValueError("evaluation policy has zero support in logged data")
    return float(
        SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(
            reward=arrays.reward,
            action=arrays.action,
            action_dist=arrays.action_dist,
            position=arrays.position,
            pscore=arrays.pscore,
        )
    )


def direct_method(inputs: OpeInputs) -> float:
    data = inputs.validated()
    if data.q_evaluation is None:
        raise ValueError("q_evaluation is required for Direct Method")
    arrays = _to_obp_arrays(
        OpeInputs(
            reward=data.reward,
            behavior_propensity=data.behavior_propensity,
            evaluation_propensity=data.evaluation_propensity,
            q_logged=data.q_evaluation,
            q_evaluation=data.q_evaluation,
        ),
        require_reward_model=True,
    )
    assert arrays.estimated_rewards is not None
    return float(
        DirectMethod().estimate_policy_value(
            action_dist=arrays.action_dist,
            estimated_rewards_by_reg_model=arrays.estimated_rewards,
            position=arrays.position,
        )
    )


def doubly_robust(inputs: OpeInputs) -> float:
    arrays = _to_obp_arrays(inputs, require_reward_model=True)
    assert arrays.estimated_rewards is not None
    return float(
        DoublyRobust().estimate_policy_value(
            reward=arrays.reward,
            action=arrays.action,
            action_dist=arrays.action_dist,
            position=arrays.position,
            pscore=arrays.pscore,
            estimated_rewards_by_reg_model=arrays.estimated_rewards,
        )
    )


def effective_sample_size(inputs: OpeInputs) -> float:
    weights = inputs.validated().importance_weight
    squared_sum = np.square(weights).sum()
    return 0.0 if squared_sum == 0 else float(weights.sum() ** 2 / squared_sum)
