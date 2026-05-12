from __future__ import annotations

import numpy as np


def resample_times(times: np.ndarray, target_hz: float, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    start = float(times.min())
    stop = float(times.max())
    step = 1.0 / target_hz
    warped = np.arange(start, stop + step * 0.5, step, dtype=np.float32)
    if jitter > 0:
        warped = warped + rng.normal(0.0, jitter * step, size=warped.shape).astype(np.float32)
        warped = np.clip(warped, start, stop)
        warped = np.unique(np.sort(warped))
    return warped


def interpolate_state(times: np.ndarray, state: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    columns = [np.interp(query_times, times, state[:, idx]) for idx in range(state.shape[1])]
    return np.stack(columns, axis=1).astype(np.float32)

