import numpy as np

from bandit_engine.reward_model import cross_fitted_action_position_means


def test_cross_fitted_means_return_valid_predictions() -> None:
    action = np.tile(np.array([0, 1, 0, 1]), 20)
    position = np.tile(np.array([0, 0, 1, 1]), 20)
    reward = np.tile(np.array([1.0, 0.0, 0.0, 1.0]), 20)
    policy = np.full((2, 2), 0.5)
    q_logged, q_evaluation = cross_fitted_action_position_means(
        action,
        position,
        reward,
        policy,
        n_folds=4,
        seed=3,
    )
    assert q_logged.shape == reward.shape
    assert q_evaluation.shape == reward.shape
    assert np.all((q_logged >= 0) & (q_logged <= 1))
    assert np.all((q_evaluation >= 0) & (q_evaluation <= 1))
