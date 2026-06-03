from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiments.common import ROOT
from experiments.world_model_common import load_feature_target_arrays
from models.world_model import RidgeEnsembleWorldModel, TARGET_FEATURES, regression_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--outdir", type=str, default=str(ROOT / "results" / "world_model" / "eval"))
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    x, y, _, _ = load_feature_target_arrays(args.data)
    model = RidgeEnsembleWorldModel.load(args.model)
    pred, uncertainty = model.predict(x)
    pd.DataFrame(regression_metrics(y, pred)).to_csv(outdir / "eval_metrics.csv", index=False)
    pd.DataFrame(pred, columns=[f"pred_{name}" for name in TARGET_FEATURES]).to_csv(outdir / "eval_predictions.csv", index=False)
    pd.DataFrame(uncertainty, columns=[f"std_{name}" for name in TARGET_FEATURES]).to_csv(outdir / "eval_uncertainty.csv", index=False)
    print(f"Saved world model evaluation artifacts to: {outdir}")


if __name__ == "__main__":
    main()
