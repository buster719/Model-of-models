from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.config import load_config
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(CONFIG_BY_MODEL), default="gru")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    config_path = Path(args.config or CONFIG_BY_MODEL[args.model])
    config = load_config(config_path)
    if args.data_dir is not None:
        data_dir = Path(args.data_dir)
        config.setdefault("data", {})["events_path"] = str(data_dir / "events.jsonl")
        config.setdefault("data", {})["metadata_path"] = str(data_dir / "metadata.json")
        config.setdefault("data", {})["trajectory_path"] = str(data_dir / "trajectory.npz")
    if args.output_dir is not None:
        config.setdefault("training", {})["output_dir"] = args.output_dir
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    config.setdefault("training", {})["output_dir"] = config["training"].get("output_dir", f"outputs/runs/{args.model}")
    metrics = train_model(args.model, config)
    print(metrics)


if __name__ == "__main__":
    main()
