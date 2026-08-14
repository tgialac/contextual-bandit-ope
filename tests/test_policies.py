import numpy as np
import pytest

from bandit_engine.policies import bernoulli_ts_action_distribution


def test_bernoulli_ts_distribution_is_normalized_per_position() -> None:
    distribution = bernoulli_ts_action_distribution(
        np.array([2.0, 3.0, 4.0]),
        np.array([4.0, 3.0, 2.0]),
        slate_size=2,
        n_simulations=5_000,
        batch_size=500,
        seed=7,
    )
    assert distribution.shape == (3, 2)
    assert distribution.sum(axis=0) == pytest.approx(np.ones(2))
    assert np.all((distribution >= 0) & (distribution <= 1))


def test_bernoulli_ts_distribution_is_reproducible() -> None:
    kwargs = {
        "alpha": np.array([1.0, 2.0, 3.0]),
        "beta": np.array([3.0, 2.0, 1.0]),
        "n_simulations": 100,
        "seed": 9,
    }
    assert np.array_equal(
        bernoulli_ts_action_distribution(**kwargs),
        bernoulli_ts_action_distribution(**kwargs),
    )
