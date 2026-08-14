from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Literal

import numpy as np
import polars as pl

Variant = Literal["control", "treatment"]


def assign_variant(
    assignment_unit_id: str,
    *,
    experiment_id: str,
    challenger_allocation: float,
    salt: str,
) -> Variant:
    if not assignment_unit_id or not experiment_id or not salt:
        raise ValueError("assignment_unit_id, experiment_id, and salt are required")
    if not 0 <= challenger_allocation <= 1:
        raise ValueError("challenger_allocation must be between zero and one")
    payload = f"{salt}:{experiment_id}:{assignment_unit_id}".encode()
    bucket = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") / 2**64
    return "treatment" if bucket < challenger_allocation else "control"


@dataclass(frozen=True)
class VariantStats:
    n: int
    reward_sum: float
    reward_squared_sum: float

    @property
    def mean(self) -> float:
        return self.reward_sum / self.n if self.n else float("nan")

    @property
    def variance(self) -> float:
        if self.n < 2:
            return float("nan")
        return (self.reward_squared_sum - self.reward_sum**2 / self.n) / (self.n - 1)

    def as_dict(self) -> dict[str, float | int]:
        return {"n": self.n, "reward_sum": self.reward_sum, "mean": self.mean}


def analyze_experiment(
    control: VariantStats,
    treatment: VariantStats,
    *,
    confidence: float = 0.95,
    min_samples_per_variant: int = 100_000,
    minimum_effect: float = 0.0,
) -> dict[str, object]:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    enough_data = min(control.n, treatment.n) >= min_samples_per_variant
    if control.n < 2 or treatment.n < 2:
        return {
            "control": control.as_dict(),
            "treatment": treatment.as_dict(),
            "enough_data": False,
            "decision": "continue",
        }

    difference = treatment.mean - control.mean
    standard_error = float(np.sqrt(treatment.variance / treatment.n + control.variance / control.n))
    critical = NormalDist().inv_cdf(0.5 + confidence / 2)
    lower = difference - critical * standard_error
    upper = difference + critical * standard_error
    if not enough_data:
        decision = "continue"
    elif lower > minimum_effect:
        decision = "promote"
    elif upper < -minimum_effect:
        decision = "rollback"
    else:
        decision = "continue"

    return {
        "control": control.as_dict(),
        "treatment": treatment.as_dict(),
        "absolute_uplift": difference,
        "relative_uplift": difference / control.mean if control.mean else None,
        "confidence_interval": {
            "confidence": confidence,
            "lower": lower,
            "upper": upper,
            "standard_error": standard_error,
        },
        "enough_data": enough_data,
        "decision": decision,
    }


class ExperimentStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiment_decisions (
                    experiment_id TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    assignment_unit_id TEXT NOT NULL,
                    variant TEXT NOT NULL CHECK (variant IN ('control', 'treatment')),
                    action INTEGER NOT NULL,
                    propensity REAL NOT NULL CHECK (propensity > 0 AND propensity <= 1),
                    policy_version TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    context_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (experiment_id, request_id)
                );
                CREATE TABLE IF NOT EXISTS experiment_outcomes (
                    experiment_id TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    reward REAL NOT NULL,
                    observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (experiment_id, request_id),
                    FOREIGN KEY (experiment_id, request_id)
                        REFERENCES experiment_decisions(experiment_id, request_id)
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def record_decision(
        self,
        *,
        request_id: str,
        experiment_id: str,
        request_fingerprint: str,
        assignment_unit_id: str,
        variant: Variant,
        action: int,
        propensity: float,
        policy_version: str,
        latency_ms: float,
        context: dict[str, object],
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO experiment_decisions (
                    experiment_id, request_id, request_fingerprint,
                    assignment_unit_id, variant, action,
                    propensity, policy_version, latency_ms, context_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    request_id,
                    request_fingerprint,
                    assignment_unit_id,
                    variant,
                    action,
                    propensity,
                    policy_version,
                    latency_ms,
                    json.dumps(context, separators=(",", ":"), sort_keys=True),
                ),
            )

    def decision(self, experiment_id: str, request_id: str) -> dict[str, object] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT request_fingerprint, assignment_unit_id, variant, action,
                       propensity, policy_version, latency_ms
                FROM experiment_decisions
                WHERE experiment_id = ? AND request_id = ?
                """,
                (experiment_id, request_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "request_fingerprint": row[0],
            "assignment_unit_id": row[1],
            "variant": row[2],
            "action": row[3],
            "propensity": row[4],
            "policy_version": row[5],
            "latency_ms": row[6],
        }

    def record_outcome(self, experiment_id: str, request_id: str, reward: float) -> None:
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        with self._connect() as connection:
            decision_exists = connection.execute(
                """
                SELECT 1 FROM experiment_decisions
                WHERE experiment_id = ? AND request_id = ?
                """,
                (experiment_id, request_id),
            ).fetchone()
            if decision_exists is None:
                raise LookupError("decision not found")
            existing = connection.execute(
                """
                SELECT reward FROM experiment_outcomes
                WHERE experiment_id = ? AND request_id = ?
                """,
                (experiment_id, request_id),
            ).fetchone()
            if existing is not None:
                if float(existing[0]) != float(reward):
                    raise RuntimeError("outcome is immutable once recorded")
                return
            connection.execute(
                """
                INSERT INTO experiment_outcomes (experiment_id, request_id, reward)
                VALUES (?, ?, ?)
                """,
                (experiment_id, request_id, reward),
            )

    def stats(
        self, experiment_id: str, *, max_samples_per_variant: int | None = None
    ) -> dict[Variant, VariantStats]:
        sample_limit = max_samples_per_variant or 9_223_372_036_854_775_807
        if sample_limit <= 0:
            raise ValueError("max_samples_per_variant must be positive")
        with self._connect() as connection:
            rows = connection.execute(
                """
                WITH completed AS (
                    SELECT d.variant, d.assignment_unit_id, d.request_id,
                           o.reward AS unit_reward, o.observed_at,
                           ROW_NUMBER() OVER (
                               PARTITION BY d.variant, d.assignment_unit_id
                               ORDER BY o.observed_at, d.request_id
                           ) AS outcome_number
                    FROM experiment_decisions d
                    JOIN experiment_outcomes o USING (experiment_id, request_id)
                    WHERE d.experiment_id = ?
                ), per_unit AS (
                    SELECT variant, assignment_unit_id, unit_reward,
                           observed_at AS first_observed_at
                    FROM completed
                    WHERE outcome_number = 1
                ), ranked AS (
                    SELECT variant, unit_reward,
                           ROW_NUMBER() OVER (
                               PARTITION BY d.variant
                               ORDER BY first_observed_at, assignment_unit_id
                           ) AS sample_number
                    FROM per_unit d
                )
                SELECT variant, COUNT(*), SUM(unit_reward), SUM(unit_reward * unit_reward)
                FROM ranked
                WHERE sample_number <= ?
                GROUP BY variant
                """,
                (experiment_id, sample_limit),
            ).fetchall()
        result: dict[Variant, VariantStats] = {
            "control": VariantStats(0, 0.0, 0.0),
            "treatment": VariantStats(0, 0.0, 0.0),
        }
        for variant, n, reward_sum, reward_squared_sum in rows:
            result[variant] = VariantStats(n, reward_sum, reward_squared_sum)
        return result

    def assignment_counts(self, experiment_id: str) -> dict[Variant, int]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT variant, COUNT(DISTINCT assignment_unit_id)
                FROM experiment_decisions
                WHERE experiment_id = ?
                GROUP BY variant
                """,
                (experiment_id,),
            ).fetchall()
        counts: dict[Variant, int] = {"control": 0, "treatment": 0}
        for variant, count in rows:
            counts[variant] = count
        return counts

    def logged_feedback(self, experiment_id: str) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT d.request_id, d.assignment_unit_id, d.variant, d.action,
                       d.propensity, d.policy_version, d.context_json, o.reward
                FROM experiment_decisions d
                JOIN experiment_outcomes o USING (experiment_id, request_id)
                WHERE d.experiment_id = ?
                ORDER BY d.created_at, d.request_id
                """,
                (experiment_id,),
            ).fetchall()
        return [
            {
                "request_id": request_id,
                "assignment_unit_id": assignment_unit_id,
                "variant": variant,
                "action": action,
                "propensity": propensity,
                "policy_version": policy_version,
                "context": json.loads(context_json),
                "reward": reward,
            }
            for (
                request_id,
                assignment_unit_id,
                variant,
                action,
                propensity,
                policy_version,
                context_json,
                reward,
            ) in rows
        ]


def sample_ratio_mismatch(
    counts: dict[Variant, int], challenger_allocation: float
) -> dict[str, float | bool | int]:
    total = counts["control"] + counts["treatment"]
    if total == 0 or not 0 < challenger_allocation < 1:
        return {"total": total, "z_score": 0.0, "p_value": 1.0, "mismatch": False}
    expected = total * challenger_allocation
    standard_error = np.sqrt(total * challenger_allocation * (1 - challenger_allocation))
    z_score = float((counts["treatment"] - expected) / standard_error)
    p_value = float(2 * (1 - NormalDist().cdf(abs(z_score))))
    return {
        "total": total,
        "z_score": z_score,
        "p_value": p_value,
        "mismatch": p_value < 0.001,
    }


def replay_known_ab(parquet_root: Path, campaign: str) -> dict[str, object]:
    def stats_for(policy: str) -> VariantStats:
        path = parquet_root / f"open_bandit_dataset/{policy}/{campaign}/{campaign}.parquet"
        values = (
            pl.scan_parquet(path)
            .select(
                pl.len().alias("n"),
                pl.col("click").sum().alias("reward_sum"),
                (pl.col("click") * pl.col("click")).sum().alias("reward_squared_sum"),
            )
            .collect()
            .row(0, named=True)
        )
        return VariantStats(
            n=values["n"],
            reward_sum=float(values["reward_sum"]),
            reward_squared_sum=float(values["reward_squared_sum"]),
        )

    result = analyze_experiment(stats_for("random"), stats_for("bts"))
    result["campaign"] = campaign
    result["control_policy"] = "random"
    result["treatment_policy"] = "bts"
    result["source"] = "real_obd_ab_logs"
    return result
