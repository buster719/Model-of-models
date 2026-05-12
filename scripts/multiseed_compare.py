from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.config import load_config
from mom.envs.mujoco_worm import MujocoWormEnv, export_batch
from mom.metrics.boundary_stability import boundary_stability
from mom.metrics.disturbance_attribution import disturbance_attribution
from mom.metrics.timewarp_robustness import timewarp_robustness
from mom.training.trainer import train_model


CONFIG_BY_MODEL = {
    "gru": "configs/train_gru.yaml",
    "transformer": "configs/train_transformer.yaml",
    "neural_ode": "configs/train_neural_ode.yaml",
    "lnn": "configs/train_lnn.yaml",
    "lnn_placeholder": "configs/train_lnn.yaml",
    "cfc": "configs/train_cfc.yaml",
    "ltc": "configs/train_ltc.yaml",
    "ncp_cfc": "configs/train_ncp_cfc.yaml",
    "ncp_ltc": "configs/train_ncp_ltc.yaml",
    "topo_ncp_cfc": "configs/train_topo_ncp_cfc.yaml",
}

METRIC_FNS = {
    "boundary_stability": boundary_stability,
    "disturbance_attribution": disturbance_attribution,
    "timewarp_robustness": timewarp_robustness,
}


def score_run(run_dir: Path, trajectory_path: Path, metrics: list[str], debug_metrics: bool = False) -> dict:
    scores = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    boundary = np.load(run_dir / "boundary.npy")
    error = np.load(run_dir / "prediction_error.npy")
    trajectory = np.load(trajectory_path)
    external_mask = trajectory["external_mask"] if "external_mask" in trajectory else None
    query_times = trajectory["query_times"] if "query_times" in trajectory else None
    metadata_path = trajectory_path.with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    perturbation_log = metadata.get("perturbation_log")
    for metric in metrics:
        if metric in METRIC_FNS:
            scores.update(
                METRIC_FNS[metric](
                    boundary=boundary,
                    error=error,
                    external_mask=external_mask,
                    query_times=query_times,
                    perturbation_log=perturbation_log,
                    debug=debug_metrics,
                )
            )
    return scores


def aggregate(per_seed: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for model, rows in per_seed.items():
        keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float))})
        summary[model] = {}
        for key in keys:
            values = np.asarray([row[key] for row in rows if key in row], dtype=np.float64)
            if values.size:
                summary[model][f"{key}_mean"] = float(values.mean())
                summary[model][f"{key}_std"] = float(values.std(ddof=0))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-config", default="configs/env_worm.yaml")
    parser.add_argument("--models", nargs="+", default=["gru", "transformer", "neural_ode", "lnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 23])
    parser.add_argument("--metrics", nargs="+", default=["boundary_stability", "timewarp_robustness", "disturbance_attribution"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/multiseed")
    parser.add_argument("--debug-metrics", action="store_true")
    parser.add_argument("--perturb-force-scale", type=float, default=1.0)
    args = parser.parse_args()

    base_env_config = load_config(args.env_config)
    root = Path(args.output_dir)
    per_seed: dict[str, list[dict]] = {model: [] for model in args.models}
    report: dict[str, object] = {"seeds": args.seeds, "metrics": args.metrics, "runs": {}, "summary": {}}

    for seed in args.seeds:
        seed_dir = root / f"seed_{seed}"
        data_dir = seed_dir / "data"
        env_config = deepcopy(base_env_config)
        env_config.setdefault("env", {})["seed"] = seed
        env_config.setdefault("env", {})["output_dir"] = str(data_dir)
        perturb = env_config.setdefault("perturbations", {})
        perturb["min_force"] = float(perturb.get("min_force", 0.5)) * args.perturb_force_scale
        perturb["max_force"] = float(perturb.get("max_force", 2.0)) * args.perturb_force_scale
        print(f"[seed {seed}] collecting MuJoCo trajectory")
        batch = MujocoWormEnv(env_config).collect()
        export_batch(batch, data_dir)

        seed_report = {}
        for model_name in args.models:
            print(f"[seed {seed}] training {model_name}")
            train_config = load_config(CONFIG_BY_MODEL[model_name])
            train_config["data"] = {
                "events_path": str(data_dir / "events.jsonl"),
                "metadata_path": str(data_dir / "metadata.json"),
                "trajectory_path": str(data_dir / "trajectory.npz"),
            }
            train_config.setdefault("training", {})["output_dir"] = str(seed_dir / "runs" / model_name)
            if args.epochs is not None:
                train_config["training"]["epochs"] = args.epochs
            train_model(model_name, train_config)
            scores = score_run(
                seed_dir / "runs" / model_name,
                data_dir / "trajectory.npz",
                args.metrics,
                debug_metrics=args.debug_metrics,
            )
            per_seed[model_name].append(scores)
            seed_report[model_name] = scores
        report["runs"][str(seed)] = seed_report

    report["summary"] = aggregate(per_seed)
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "multiseed_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
