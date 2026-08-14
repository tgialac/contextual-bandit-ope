from pathlib import Path

import pytest

from bandit_engine.experimentation import (
    ExperimentStore,
    VariantStats,
    analyze_experiment,
    assign_variant,
    sample_ratio_mismatch,
)


def test_assignment_is_stable_and_near_target_allocation() -> None:
    assignments = [
        assign_variant(
            str(index),
            experiment_id="exp-1",
            challenger_allocation=0.1,
            salt="secret",
        )
        for index in range(10_000)
    ]
    assert assignments == [
        assign_variant(
            str(index),
            experiment_id="exp-1",
            challenger_allocation=0.1,
            salt="secret",
        )
        for index in range(10_000)
    ]
    assert assignments.count("treatment") / len(assignments) == pytest.approx(0.1, abs=0.01)


def test_analyzer_promotes_and_rolls_back() -> None:
    control = VariantStats(100_000, 1_000, 1_000)
    winner = VariantStats(100_000, 1_500, 1_500)
    loser = VariantStats(100_000, 500, 500)
    assert analyze_experiment(control, winner)["decision"] == "promote"
    assert analyze_experiment(control, loser)["decision"] == "rollback"


def test_store_joins_delayed_outcomes(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "experiment.db")
    for index, variant in enumerate(("control", "treatment")):
        request_id = f"request-{index}"
        store.record_decision(
            request_id=request_id,
            experiment_id="exp",
            request_fingerprint=f"fingerprint-{index}",
            assignment_unit_id=f"user-{index}",
            variant=variant,
            action=index,
            propensity=0.5,
            policy_version=variant,
            latency_ms=1.0,
            context={"position": 0},
        )
        store.record_outcome("exp", request_id, float(index))
    stats = store.stats("exp", max_samples_per_variant=1)
    assert stats["control"].mean == 0.0
    assert stats["treatment"].mean == 1.0
    feedback = store.logged_feedback("exp")
    assert feedback[0]["context"] == {"position": 0}
    assert feedback[1]["propensity"] == 0.5


def test_store_counts_assignment_units_and_freezes_first_outcome(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "experiment.db")
    decisions = (
        ("control-a", "user-control", "control", 0.0),
        ("control-b", "user-control", "control", 1.0),
        ("treatment-a", "user-treatment", "treatment", 1.0),
    )
    for request_id, unit, variant, reward in decisions:
        store.record_decision(
            request_id=request_id,
            experiment_id="exp",
            request_fingerprint=request_id,
            assignment_unit_id=unit,
            variant=variant,
            action=0,
            propensity=0.5,
            policy_version=variant,
            latency_ms=1.0,
            context={},
        )
        store.record_outcome("exp", request_id, reward)

    assert store.assignment_counts("exp") == {"control": 1, "treatment": 1}
    stats = store.stats("exp", max_samples_per_variant=1)
    assert stats["control"].mean == 0.0
    assert stats["treatment"].mean == 1.0


def test_outcomes_are_idempotent_but_immutable(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path / "experiment.db")
    store.record_decision(
        request_id="request",
        experiment_id="exp",
        request_fingerprint="fingerprint",
        assignment_unit_id="user",
        variant="control",
        action=0,
        propensity=0.5,
        policy_version="principal",
        latency_ms=1.0,
        context={},
    )
    store.record_outcome("exp", "request", 1.0)
    store.record_outcome("exp", "request", 1.0)
    with pytest.raises(RuntimeError, match="immutable"):
        store.record_outcome("exp", "request", 0.0)
    with pytest.raises(LookupError, match="not found"):
        store.record_outcome("exp", "missing", 0.0)


def test_sample_ratio_mismatch_detects_broken_allocation() -> None:
    assert not sample_ratio_mismatch({"control": 9_000, "treatment": 1_000}, 0.1)["mismatch"]
    assert sample_ratio_mismatch({"control": 8_000, "treatment": 2_000}, 0.1)["mismatch"]
