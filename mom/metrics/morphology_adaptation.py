from __future__ import annotations

import numpy as np


def morphology_adaptation(boundary: np.ndarray, change_index: int | None = None, threshold: float = 0.05, **_: object) -> dict[str, float]:
    if change_index is None or change_index >= boundary.shape[0] - 2:
        return {"morphology_recovery_steps": 0.0}
    baseline = boundary[:change_index].mean(axis=0)
    diffs = np.abs(boundary[change_index:] - baseline).mean(axis=1)
    recovered = np.flatnonzero(diffs < threshold)
    steps = float(recovered[0]) if recovered.size else float(len(diffs))
    return {"morphology_recovery_steps": steps}

