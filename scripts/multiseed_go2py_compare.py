from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.config import load_config
from mom.training.trainer import train_model
from scripts.multiseed_compare import CONFIG_BY_MODEL, aggregate, score_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed Go2Py XML fan/radar comparison.")
    parser.add_argument("--models", nargs="+", default=["gru", "transformer", "neural_ode", "lnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 23])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--output-dir", default="outputs_go2/multiseed_xml_dynamic_fan")
    parser.add_argument("--base-x-vel", type=float, default=0.30)
    parser.add_argument("--metrics", nargs="+", default=["boundary_stability", "timewarp_robustness", "disturbance_attribution"])
    parser.add_argument("--no-pulse", action="store_true")
    parser.add_argument("--no-component-xml", action="store_true")
    parser.add_argument("--stone", action="store_true")
    args = parser.parse_args()

    root = Path(args.output_dir)
    per_seed: dict[str, list[dict]] = {model: [] for model in args.models}
    report: dict[str, object] = {"seeds": args.seeds, "metrics": args.metrics, "runs": {}, "summary": {}}

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        x_vel = float(args.base_x_vel + rng.uniform(-0.07, 0.07))
        y_vel = float(rng.uniform(-0.025, 0.025))
        yaw_vel = float(rng.uniform(-0.08, 0.08))
        stone_angle = float(rng.choice(np.asarray([-45.0, -25.0, 0.0, 25.0, 45.0])))
        seed_dir = root / f"seed_{seed}"
        data_dir = seed_dir / "data"
        print(f"[seed {seed}] collecting Go2Py XML data x={x_vel:.3f} y={y_vel:.3f} yaw={yaw_vel:.3f}")
        collect_cmd = [
                sys.executable,
                "scripts/collect_go2py_data.py",
                "--duration",
                str(args.duration),
                "--output-dir",
                str(data_dir),
                "--x-vel",
                str(x_vel),
                "--y-vel",
                str(y_vel),
                "--yaw-vel",
                str(yaw_vel),
        ]
        if args.no_pulse:
            collect_cmd.append("--no-pulse")
        if args.no_component_xml:
            collect_cmd.append("--no-component-xml")
        if args.stone:
            collect_cmd.extend(
                [
                    "--stone",
                    "--stone-start-time",
                    "0.8",
                    "--stone-speed",
                    "1.25",
                    "--stone-radius",
                    "0.05",
                    "--stone-mass",
                    "0.25",
                    "--stone-start-distance",
                    "0.95",
                    "--stone-angle-deg",
                    str(stone_angle),
                ]
            )
        subprocess.run(collect_cmd, check=True)

        seed_report = {"commands": {"x_vel": x_vel, "y_vel": y_vel, "yaw_vel": yaw_vel}, "models": {}}
        for model_name in args.models:
            print(f"[seed {seed}] training {model_name}")
            train_config = load_config(CONFIG_BY_MODEL[model_name])
            train_config["data"] = {
                "events_path": str(data_dir / "events.jsonl"),
                "metadata_path": str(data_dir / "metadata.json"),
                "trajectory_path": str(data_dir / "trajectory.npz"),
            }
            train_config.setdefault("training", {})["output_dir"] = str(seed_dir / "runs" / model_name)
            train_config["training"]["epochs"] = args.epochs
            train_config["training"]["seed"] = seed
            train_model(model_name, train_config)
            scores = score_run(seed_dir / "runs" / model_name, data_dir / "trajectory.npz", args.metrics)
            per_seed[model_name].append(scores)
            seed_report["models"][model_name] = scores
        report["runs"][str(seed)] = seed_report

    report["summary"] = aggregate(per_seed)
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "multiseed_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
