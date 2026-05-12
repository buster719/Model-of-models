from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.metrics.boundary_stability import boundary_stability
from mom.metrics.disturbance_attribution import disturbance_attribution


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/runs/gru")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    metrics_path = run_dir / "metrics.json"
    scores = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    boundary_path = run_dir / "boundary.npy"
    if boundary_path.exists():
        boundary = np.load(boundary_path)
        scores.update(boundary_stability(boundary))
        scores.update(disturbance_attribution(boundary))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
