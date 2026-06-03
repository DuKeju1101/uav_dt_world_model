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
    parser.add_argument("--outdir", type=str, default=str(ROOT / "results" / "world_model" / "model"))
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    x, y, x_cols, y_cols = load_feature_target_arrays(args.data)
    model = RidgeEnsembleWorldModel(ridge=args.ridge, ensemble_size=args.ensemble_size, seed=args.seed).fit(x, y)
    pred, uncertainty = model.predict(x)
    metrics = pd.DataFrame(regression_metrics(y, pred))
    metrics.to_csv(outdir / "train_metrics.csv", index=False)
    uncertainty_df = pd.DataFrame(
        {
            "target": TARGET_FEATURES,
            "mean_predictive_std": [float(uncertainty[:, idx].mean()) for idx in range(len(TARGET_FEATURES))],
        }
    )
    uncertainty_df.to_csv(outdir / "train_uncertainty.csv", index=False)
    model.save(
        outdir / "ridge_ensemble_world_model.npz",
        metadata={
            "data_path": str(args.data),
            "x_columns": x_cols,
            "y_columns": y_cols,
        },
    )
    print(f"Saved world model artifacts to: {outdir}")


if __name__ == "__main__":
    main()
