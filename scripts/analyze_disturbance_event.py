from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def choose_event(perturbations: list[dict], event_index: int | None, body_part: int | None) -> tuple[int, dict]:
    if not perturbations:
        raise ValueError("metadata.json has no perturbation_log entries.")
    if event_index is not None:
        return event_index, perturbations[event_index]
    if body_part is not None:
        for idx, event in enumerate(perturbations):
            if int(event["body_part_id"]) == body_part:
                return idx, event
        raise ValueError(f"No perturbation found for body_part_id={body_part}.")
    return 0, perturbations[0]


def pick_control_body(target_body: int, body_count: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    return 0 if target_body != 0 else min(1, body_count - 1)


def local_event_analysis(
    boundary: np.ndarray,
    query_times: np.ndarray,
    event: dict,
    control_body: int,
    pre_steps: int,
    post_steps: int,
) -> dict:
    target_body = int(event["body_part_id"])
    event_t = float(event["start"])
    center_idx = int(np.argmin(np.abs(query_times - event_t)))
    start_idx = max(0, center_idx - pre_steps)
    end_idx = min(boundary.shape[0], center_idx + post_steps + 1)
    window = slice(start_idx, end_idx)

    rel_steps = np.arange(start_idx, end_idx) - center_idx
    rel_time = query_times[window] - query_times[center_idx]
    target = boundary[window, target_body]
    control = boundary[window, control_body]
    pre_mask = np.arange(start_idx, end_idx) < center_idx
    event_mask = np.arange(start_idx, end_idx) >= center_idx

    target_pre = float(target[pre_mask].mean()) if pre_mask.any() else float(target[0])
    control_pre = float(control[pre_mask].mean()) if pre_mask.any() else float(control[0])
    target_min_post = float(target[event_mask].min()) if event_mask.any() else float(target.min())
    control_min_post = float(control[event_mask].min()) if event_mask.any() else float(control.min())

    return {
        "event_start": event_t,
        "event_end": float(event["end"]),
        "target_body": target_body,
        "control_body": int(control_body),
        "center_index": center_idx,
        "window_start_index": start_idx,
        "window_end_index": end_idx - 1,
        "target_pre_mean": target_pre,
        "target_min_from_event": target_min_post,
        "target_drop": float(target_pre - target_min_post),
        "control_pre_mean": control_pre,
        "control_min_from_event": control_min_post,
        "control_drop": float(control_pre - control_min_post),
        "local_contrast_drop": float((target_pre - target_min_post) - (control_pre - control_min_post)),
        "series": {
            "relative_steps": rel_steps.tolist(),
            "relative_time": rel_time.astype(float).tolist(),
            "target_boundary": target.astype(float).tolist(),
            "control_boundary": control.astype(float).tolist(),
        },
    }


def plot_analysis(result: dict, output_path: Path) -> None:
    series = result["series"]
    rel_time = np.asarray(series["relative_time"], dtype=float)
    target = np.asarray(series["target_boundary"], dtype=float)
    control = np.asarray(series["control_boundary"], dtype=float)

    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.plot(rel_time, target, marker="o", linewidth=1.8, label=f"B body {result['target_body']}")
    ax.plot(rel_time, control, marker="o", linewidth=1.4, label=f"B body {result['control_body']}")
    ax.axvline(0.0, color="#222222", linewidth=1.0, linestyle="--", label="perturbation start")
    ax.set_xlabel("time from perturbation start (s)")
    ax.set_ylabel("B(t)")
    ax.set_title("Local disturbance event analysis")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--event-index", type=int, default=None)
    parser.add_argument("--body-part", type=int, default=None)
    parser.add_argument("--control-body", type=int, default=None)
    parser.add_argument("--pre-steps", type=int, default=10)
    parser.add_argument("--post-steps", type=int, default=10)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "event_analysis"
    boundary = np.load(run_dir / "boundary.npy")
    trajectory = np.load(data_dir / "trajectory.npz")
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    query_times = trajectory["query_times"]

    event_index, event = choose_event(metadata.get("perturbation_log", []), args.event_index, args.body_part)
    control_body = pick_control_body(int(event["body_part_id"]), boundary.shape[1], args.control_body)
    result = local_event_analysis(boundary, query_times, event, control_body, args.pre_steps, args.post_steps)
    result["event_index"] = event_index

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"event_{event_index}_body_{result['target_body']}.json"
    png_path = output_dir / f"event_{event_index}_body_{result['target_body']}.png"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot_analysis(result, png_path)

    print(json.dumps({k: v for k, v in result.items() if k != "series"}, indent=2))
    print(f"wrote {json_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
