from __future__ import annotations

import numpy as np


def timewarp_robustness(boundary: np.ndarray, warped_boundary: np.ndarray | None = None, **_: object) -> dict[str, float]:
    if warped_boundary is None:
        if boundary.shape[0] < 4:
            return {"timewarp_robustness": 1.0, "timewarp_mse": 0.0}
        source = np.arange(boundary.shape[0])
        sparse_idx = np.unique(np.linspace(0, boundary.shape[0] - 1, max(2, int(boundary.shape[0] * 0.73))).astype(int))
        reconstructed = np.stack(
            [np.interp(source, sparse_idx, boundary[sparse_idx, col]) for col in range(boundary.shape[1])],
            axis=1,
        )
        mse = float(np.mean((boundary - reconstructed) ** 2))
        return {"timewarp_robustness": float(1.0 / (1.0 + mse)), "timewarp_mse": mse}
    n = min(boundary.shape[0], warped_boundary.shape[0])
    if n == 0:
        return {"timewarp_robustness": 0.0}
    mse = float(np.mean((boundary[:n] - warped_boundary[:n]) ** 2))
    return {"timewarp_robustness": float(1.0 / (1.0 + mse)), "timewarp_mse": mse}
