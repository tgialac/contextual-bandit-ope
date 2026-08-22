from __future__ import annotations

import argparse
import json
from pathlib import Path

from bandit_engine.contextual import benchmark_contextual_policies, nonuniform_gamma_sweep


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the fixed-gamma policy benchmark.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/parquet"),
        help="Directory containing the converted Open Bandit Dataset files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path. Without it, the full result is printed.",
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--n-simulations", type=int, default=1_000_000)
    parser.add_argument("--prediction-batch-size", type=int, default=5_000)
    parser.add_argument("--time-block-hours", type=int, default=1)
    parser.add_argument("--n-bootstrap", type=int, default=2_000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = benchmark_contextual_policies(
        args.data_root,
        configs=nonuniform_gamma_sweep(),
        n_simulations=args.n_simulations,
        prediction_batch_size=args.prediction_batch_size,
        time_block_hours=args.time_block_hours,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "decision": result["decision"],
                    "selected_policy": result["selection"]["selected_policy"],
                    "rows": result["rows"],
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
