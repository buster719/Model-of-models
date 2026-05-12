from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.data.go2_sources import load_go2_npz
from mom.envs.unitree_go2 import export_go2_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert normalized Go2 real/sim arrays to Phase 1 dataset files.")
    parser.add_argument("--input", required=True, help="NPZ with joint_pos, joint_vel, foot_contact, and optional actions/root arrays.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source", default="real_go2_dataset")
    args = parser.parse_args()

    batch = load_go2_npz(args.input, source=args.source)
    paths = export_go2_batch(batch, args.output_dir)
    print(f"wrote {paths['trajectory']}")
    print(f"wrote {paths['events']}")
    print(f"wrote {paths['metadata']}")


if __name__ == "__main__":
    main()
