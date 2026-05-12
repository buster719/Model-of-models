from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.config import load_config
from mom.envs.mujoco_worm import MujocoWormEnv, export_batch
from mom.envs.unitree_go2 import UnitreeGo2Env, export_go2_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/env_worm.yaml")
    parser.add_argument("--env", choices=["worm", "go2"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--perturb-force-scale", type=float, default=None)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if args.seed is not None:
        config.setdefault("env", {})["seed"] = args.seed
    if args.output_dir is not None:
        config.setdefault("env", {})["output_dir"] = args.output_dir
    if args.perturb_force_scale is not None:
        perturb = config.setdefault("perturbations", {})
        perturb["min_force"] = float(perturb.get("min_force", 0.5)) * args.perturb_force_scale
        perturb["max_force"] = float(perturb.get("max_force", 2.0)) * args.perturb_force_scale

    env_name = args.env or ("go2" if "go2" in config else "worm")
    if env_name == "go2":
        env = UnitreeGo2Env(config)
        batch = env.collect()
        paths = export_go2_batch(batch, config["env"].get("output_dir", "outputs_go2"))
    else:
        env = MujocoWormEnv(config)
        batch = env.collect()
        paths = export_batch(batch, config["env"].get("output_dir", "outputs"))
    print(f"wrote {paths['trajectory']}")
    print(f"wrote {paths['events']}")
    print(f"wrote {paths['metadata']}")


if __name__ == "__main__":
    main()
