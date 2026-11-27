"""Create paper-ready metrics from one or more completed training runs.

Examples:
  python scripts/analyze_results.py --runs runs/full_seed42
  python scripts/analyze_results.py --runs runs/full_seed42 runs/full_seed43 runs/full_seed44
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from traffic_retrieval.metrics import traffic_metrics


HORIZONS = {"15_min": 2, "30_min": 5, "60_min": 11}


def single_run_analysis(run_dir: Path) -> dict[str, object]:
    archive = np.load(run_dir / "predictions.npz")
    prediction, target = archive["prediction"], archive["target"]
    metadata = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    result: dict[str, object] = {
        "run": str(run_dir),
        "overall_test": metadata["test"],
        "horizons": {},
    }
    for label, step in HORIZONS.items():
        result["horizons"][label] = traffic_metrics(prediction[:, step, :], target[:, step, :])

    # Congestion uses only the observed 60-minute input, not future ground truth.
    if "history_speed" in archive and "congestion_threshold_speed" in metadata:
        window_mean_speed = archive["history_speed"].mean(axis=(1, 2))
        high = window_mean_speed < metadata["congestion_threshold_speed"]
        conditions: dict[str, object] = {"high_congestion_count": int(high.sum()), "normal_count": int((~high).sum())}
        for label, step in HORIZONS.items():
            conditions[label] = {
                "high_congestion": traffic_metrics(prediction[high, step, :], target[high, step, :]) if high.any() else None,
                "normal": traffic_metrics(prediction[~high, step, :], target[~high, step, :]) if (~high).any() else None,
            }
        result["traffic_conditions"] = conditions
    return result


def seed_summary(analyses: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {"number_of_runs": len(analyses), "horizons": {}}
    for label in HORIZONS:
        summary["horizons"][label] = {}
        for metric in ("mae", "rmse", "mape"):
            values = np.asarray([entry["horizons"][label][metric] for entry in analyses], dtype=float)
            summary["horizons"][label][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "values": values.tolist(),
            }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        "--run-dir",
        dest="runs",
        nargs="+",
        required=True,
        help="One or more run directories to analyze",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    analyses = [single_run_analysis(Path(run)) for run in args.runs]
    payload: dict[str, object] = {"runs": analyses}
    if len(analyses) > 1:
        payload["seed_summary"] = seed_summary(analyses)
    output = Path(args.runs[0]) / ("seed_summary.json" if len(analyses) > 1 else "analysis.json")
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nSaved analysis to {output}")


if __name__ == "__main__":
    main()
