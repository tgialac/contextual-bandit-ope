from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def cross_fitted_action_position_means(
    action: IntArray,
    position: IntArray,
    reward: FloatArray,
    evaluation_action_distribution: FloatArray,
    *,
    n_folds: int = 3,
    prior_strength: float = 10.0,
    seed: int = 12345,
) -> tuple[FloatArray, FloatArray]:
    if action.ndim != 1 or position.ndim != 1 or reward.ndim != 1:
        raise ValueError("action, position, and reward must be one-dimensional")
    if len({len(action), len(position), len(reward)}) != 1 or len(reward) == 0:
        raise ValueError("inputs must be non-empty and have equal length")
    if evaluation_action_distribution.ndim != 2:
        raise ValueError("evaluation action distribution must be two-dimensional")
    n_actions, slate_size = evaluation_action_distribution.shape
    if np.any(action < 0) or np.any(action >= n_actions):
        raise ValueError("action index is out of bounds")
    if np.any(position < 0) or np.any(position >= slate_size):
        raise ValueError("position index is out of bounds")
    if n_folds < 2 or n_folds > len(reward):
        raise ValueError("n_folds must be between two and number of rows")
    if prior_strength < 0:
        raise ValueError("prior_strength cannot be negative")

    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, size=len(reward), dtype=np.int8)
    cell = position * n_actions + action
    n_cells = n_actions * slate_size
    total_count = np.bincount(cell, minlength=n_cells).astype(np.float64)
    total_reward = np.bincount(cell, weights=reward, minlength=n_cells)

    q_logged = np.empty(len(reward), dtype=np.float64)
    q_evaluation = np.empty(len(reward), dtype=np.float64)
    for fold_id in range(n_folds):
        held_out = fold == fold_id
        held_count = np.bincount(cell[held_out], minlength=n_cells)
        held_reward = np.bincount(cell[held_out], weights=reward[held_out], minlength=n_cells)
        train_count = total_count - held_count
        train_reward = total_reward - held_reward
        train_rows = len(reward) - int(held_out.sum())
        global_mean = float((reward.sum() - reward[held_out].sum()) / train_rows)
        table = (train_reward + prior_strength * global_mean) / (train_count + prior_strength)
        q_logged[held_out] = table[cell[held_out]]
        by_position = table.reshape(slate_size, n_actions)
        expected_by_position = np.sum(
            by_position * evaluation_action_distribution.T,
            axis=1,
        )
        q_evaluation[held_out] = expected_by_position[position[held_out]]

    return q_logged, q_evaluation
