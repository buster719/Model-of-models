from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_prediction_error(times: np.ndarray, error: np.ndarray, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(times, error, color="#cc3f5a", linewidth=1.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("E(t)")
    ax.set_title("Prediction error field")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_boundary(times: np.ndarray, boundary: np.ndarray, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(
        boundary.T,
        aspect="auto",
        origin="lower",
        extent=[float(times.min()), float(times.max()), 0, boundary.shape[1]],
        vmin=0,
        vmax=1,
        cmap="viridis",
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("body/contact region")
    ax.set_title("Self-boundary field B(t)")
    fig.colorbar(im, ax=ax, label="self-like")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

