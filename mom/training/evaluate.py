from __future__ import annotations

import json
from pathlib import Path

from mom.metrics.boundary_stability import boundary_stability
from mom.metrics.disturbance_attribution import disturbance_attribution
from mom.metrics.timewarp_robustness import timewarp_robustness


METRICS = {
    "boundary_stability": boundary_stability,
    "disturbance_attribution": disturbance_attribution,
    "timewarp_robustness": timewarp_robustness,
}


def write_eval_report(scores: dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)

