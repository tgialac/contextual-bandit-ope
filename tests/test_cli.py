import json
from pathlib import Path

from bandit_engine import cli


def test_cli_writes_reproducible_result_summary(tmp_path: Path, monkeypatch, capsys) -> None:
    observed: dict[str, object] = {}

    def fake_benchmark(data_root: Path, **kwargs):
        observed["data_root"] = data_root
        observed["configs"] = kwargs["configs"]
        return {
            "decision": "reject",
            "rows": 12,
            "selection": {"selected_policy": None},
        }

    monkeypatch.setattr(cli, "benchmark_contextual_policies", fake_benchmark)
    monkeypatch.setattr(cli, "nonuniform_gamma_sweep", lambda: ("profile",))
    output = tmp_path / "results.json"

    assert cli.main(["--data-root", str(tmp_path), "--output", str(output)]) == 0

    assert observed == {"data_root": tmp_path, "configs": ("profile",)}
    assert json.loads(output.read_text())["rows"] == 12
    assert json.loads(capsys.readouterr().out)["decision"] == "reject"
