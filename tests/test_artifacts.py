import json
from pathlib import Path


def test_committed_decision_artifacts_agree() -> None:
    project_root = Path(__file__).parents[1]
    offline = json.loads((project_root / "artifacts/results/offline_evaluation.json").read_text())
    summary = json.loads((project_root / "artifacts/results/summary.json").read_text())
    metadata = json.loads(
        (project_root / "artifacts/models/challenger_all.metadata.json").read_text()
    )
    summarized = summary["policy_decisions"]["all"]

    assert offline["decision"] == summarized["decision"] == metadata["decision"]
    assert (
        offline["decision_reasons"]
        == summarized["decision_reasons"]
        == metadata["decision_reasons"]
    )
    assert (
        offline["decision_warnings"]
        == summarized["decision_warnings"]
        == metadata["decision_warnings"]
    )
    assert offline["recommend_online_ab"] == offline["launch_gate"]["passed"]
    assert metadata["launch_gate"] == offline["launch_gate"]
