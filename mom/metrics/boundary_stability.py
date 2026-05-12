from __future__ import annotations

import numpy as np


def boundary_stability(boundary: np.ndarray, **_: object) -> dict[str, float]:
    if boundary.shape[0] < 2:
        return {"boundary_stability": 1.0, "boundary_variation": 0.0}
    variation = float(np.mean(np.abs(np.diff(boundary, axis=0))))
    return {"boundary_stability": float(1.0 / (1.0 + variation)), "boundary_variation": variation}

