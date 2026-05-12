from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.metrics.boundary_stability import boundary_stability
from mom.metrics.disturbance_attribution import disturbance_attribution
from mom.metrics.timewarp_robustness import timewarp_robustness


METRIC_FNS = {
    "boundary_stability": boundary_stability,
    "disturbance_attribution": disturbance_attribution,
    "timewarp_robustness": timewarp_robustness,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gru", "neural_ode"])
    parser.add_argument("--metrics", nargs="+", default=["boundary_stability", "timewarp_robustness", "disturbance_attribution"])
    parser.add_argument("--runs-dir", default="outputs/runs")
    parser.add_argument("--trajectory", default="outputs/trajectory.npz")
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--debug-metrics", action="store_true")
    args = parser.parse_args()

    trajectory = np.load(args.trajectory) if Path(args.trajectory).exists() else None
    external_mask = trajectory["external_mask"] if trajectory is not None and "external_mask" in trajectory else None
    query_times = trajectory["query_times"] if trajectory is not None and "query_times" in trajectory else None
    metadata_path = Path(args.metadata) if args.metadata else Path(args.trajectory).with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    perturbation_log = metadata.get("perturbation_log")
    report = {}
    for model in args.models:
        run_dir = Path(args.runs_dir) / model
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            report[model] = json.loads(metrics_path.read_text(encoding="utf-8"))
            boundary_path = run_dir / "boundary.npy"
            error_path = run_dir / "prediction_error.npy"
            boundary = np.load(boundary_path) if boundary_path.exists() else None
            error = np.load(error_path) if error_path.exists() else None
            for metric in args.metrics:
                if boundary is None or metric not in METRIC_FNS:
                    continue
                report[model].update(
                    METRIC_FNS[metric](
                        boundary=boundary,
                        error=error,
                        external_mask=external_mask,
                        query_times=query_times,
                        perturbation_log=perturbation_log,
                        debug=args.debug_metrics,
                    )
                )
        else:
            report[model] = {"missing": str(metrics_path)}
    print(json.dumps({"requested_metrics": args.metrics, "models": report}, indent=2))


if __name__ == "__main__":
    main()
