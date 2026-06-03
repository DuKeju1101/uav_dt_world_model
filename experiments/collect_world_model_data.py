from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiments.common import ROOT, load_config
from experiments.world_model_common import collect_world_model_rows


DEFAULT_METHODS = ["periodic", "security_risk", "security_margin", "random_budgeted", "rollout_joint"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=[str(ROOT / "configs" / "smoke.yaml")])
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--outdir", type=str, default=str(ROOT / "results" / "world_model" / "data"))
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    frames = []
    for config_path in args.configs:
        cfg = load_config(config_path)
        scenario = Path(config_path).stem
        seeds = [int(cfg["seed"]) + offset for offset in range(int(args.seed_start), int(args.seed_start) + int(args.num_seeds))]
        frames.append(
            collect_world_model_rows(
                cfg,
                scenario=scenario,
                methods=list(args.methods),
                seeds=seeds,
            )
        )

    df = pd.concat(frames, ignore_index=True)
    outpath = outdir / "world_model_transitions.csv"
    df.to_csv(outpath, index=False)
    print(f"Saved world model transition data to: {outpath}")


if __name__ == "__main__":
    main()
