from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import json

import numpy as np

from env.mobility import ALL_MOVES


OBSERVATION_FEATURES = [
    "slot_norm",
    "uav1_x_norm",
    "uav1_y_norm",
    "uav2_x_norm",
    "uav2_y_norm",
    "twin_eve_x_norm",
    "twin_eve_y_norm",
    "twin_sigma_norm",
    "aoi_norm",
    "remaining_budget_ratio",
    "pred_error_radius_norm",
    "pred_margin_norm",
    "pred_loss_ub_norm",
    "cert_slack_norm",
    "certified_safe",
    "pending_syncs_norm",
    "decision_twin_badness",
    "last_sync_bandwidth_norm",
]

ACTION_FEATURES = [
    "p_s_norm",
    "p_j_norm",
    "sync",
    "sync_bandwidth_norm",
]

TARGET_FEATURES = [
    "true_r_sec",
    "pred_r_sec",
    "outage",
    "realized_loss",
    "cert_slack",
    "eve_error",
    "twin_badness",
    "aoi",
    "remaining_budget",
]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _move_names(cfg: Dict[str, Any]) -> list[str]:
    return list(cfg.get("control", {}).get("allowed_moves", ALL_MOVES))


def _one_hot(value: str, choices: list[str]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def vectorize_observation(obs: Dict[str, Any], cfg: Dict[str, Any]) -> np.ndarray:
    area_w = max(float(cfg["area"]["width"]), 1e-12)
    area_h = max(float(cfg["area"]["height"]), 1e-12)
    episode_length = max(float(cfg["episode_length"]), 1.0)
    r_min = max(float(cfg["channel"]["r_min"]), 1e-12)
    a_max = max(float(cfg["metrics"]["a_max"]), 1e-12)
    d_max = max(float(cfg["metrics"]["d_max"]), 1e-12)
    sigma_max = max(float(cfg["metrics"]["sigma_max"]), 1e-12)
    bandwidth_max = max(float(cfg["sync"].get("bandwidth_max", 1.0)), 1e-12)

    uav1 = np.asarray(obs["uav1_pos"], dtype=float)
    uav2 = np.asarray(obs["uav2_pos"], dtype=float)
    twin = np.asarray(obs["twin_eve_pos"], dtype=float)
    values = [
        _safe_float(obs.get("slot")) / episode_length,
        uav1[0] / area_w,
        uav1[1] / area_h,
        uav2[0] / area_w,
        uav2[1] / area_h,
        twin[0] / area_w,
        twin[1] / area_h,
        _safe_float(obs.get("twin_sigma")) / sigma_max,
        _safe_float(obs.get("aoi")) / a_max,
        _safe_float(obs.get("remaining_budget_ratio")),
        _safe_float(obs.get("pred_error_radius")) / d_max,
        _safe_float(obs.get("pred_margin")) / r_min,
        _safe_float(obs.get("pred_loss_ub")) / r_min,
        _safe_float(obs.get("cert_slack")) / r_min,
        _safe_float(obs.get("certified_safe")),
        _safe_float(obs.get("pending_syncs")) / 4.0,
        _safe_float(obs.get("decision_twin_badness")),
        _safe_float(obs.get("last_sync_bandwidth")) / bandwidth_max,
    ]
    return np.clip(np.asarray(values, dtype=float), -10.0, 10.0)


def vectorize_action(action: Dict[str, Any], cfg: Dict[str, Any]) -> np.ndarray:
    p_s_max = max(max(float(x) for x in cfg["control"]["p_s_levels"]), 1e-12)
    p_j_max = max(max(float(x) for x in cfg["control"]["p_j_levels"]), 1e-12)
    bandwidth_max = max(float(cfg["sync"].get("bandwidth_max", 1.0)), 1e-12)
    moves = _move_names(cfg)
    values = [
        _safe_float(action.get("p_s", 0.0)) / p_s_max,
        _safe_float(action.get("p_j", 0.0)) / p_j_max,
        1.0 if bool(action.get("sync", False)) else 0.0,
        _safe_float(action.get("sync_bandwidth", 0.0)) / bandwidth_max,
    ]
    values.extend(_one_hot(str(action.get("move_uav1", "stay")), moves))
    values.extend(_one_hot(str(action.get("move_uav2", "stay")), moves))
    return np.asarray(values, dtype=float)


def feature_names(cfg: Dict[str, Any]) -> list[str]:
    moves = _move_names(cfg)
    names = list(OBSERVATION_FEATURES) + list(ACTION_FEATURES)
    names.extend(f"move_uav1_{name}" for name in moves)
    names.extend(f"move_uav2_{name}" for name in moves)
    return names


def target_from_info(info: Dict[str, Any]) -> np.ndarray:
    return np.asarray([_safe_float(info.get(name)) for name in TARGET_FEATURES], dtype=float)


@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Normalizer":
        mean = np.mean(values, axis=0)
        std = np.std(values, axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


class RidgeEnsembleWorldModel:
    """A compact probabilistic world model baseline.

    Each ensemble member is a bootstrapped ridge regressor that predicts
    next-step security and twin-risk targets from observation-action features.
    The ensemble standard deviation is used as a first uncertainty estimate.
    """

    def __init__(self, ridge: float = 1e-3, ensemble_size: int = 5, seed: int = 0):
        self.ridge = float(ridge)
        self.ensemble_size = int(ensemble_size)
        self.seed = int(seed)
        self.x_norm: Normalizer | None = None
        self.y_norm: Normalizer | None = None
        self.weights: list[np.ndarray] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeEnsembleWorldModel":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("x and y must be 2-D arrays")
        if len(x) != len(y):
            raise ValueError("x and y must have matching row counts")

        self.x_norm = Normalizer.fit(x)
        self.y_norm = Normalizer.fit(y)
        xz = self.x_norm.transform(x)
        yz = self.y_norm.transform(y)
        design = np.concatenate([np.ones((len(xz), 1), dtype=float), xz], axis=1)

        rng = np.random.default_rng(self.seed)
        self.weights = []
        eye = np.eye(design.shape[1], dtype=float)
        eye[0, 0] = 0.0
        for _ in range(max(1, self.ensemble_size)):
            indices = rng.integers(0, len(design), size=len(design))
            xb = design[indices]
            yb = yz[indices]
            lhs = xb.T @ xb + self.ridge * eye
            rhs = xb.T @ yb
            self.weights.append(np.linalg.solve(lhs, rhs))
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.x_norm is None or self.y_norm is None or not self.weights:
            raise ValueError("World model has not been fitted")
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        xz = self.x_norm.transform(x)
        design = np.concatenate([np.ones((len(xz), 1), dtype=float), xz], axis=1)
        preds = np.stack([self.y_norm.inverse(design @ weight) for weight in self.weights], axis=0)
        return np.mean(preds, axis=0), np.std(preds, axis=0)

    def save(self, path: str | Path, *, metadata: Dict[str, Any] | None = None) -> None:
        if self.x_norm is None or self.y_norm is None or not self.weights:
            raise ValueError("World model has not been fitted")
        payload = {
            "ridge": np.asarray([self.ridge], dtype=float),
            "ensemble_size": np.asarray([self.ensemble_size], dtype=int),
            "seed": np.asarray([self.seed], dtype=int),
            "x_mean": self.x_norm.mean,
            "x_std": self.x_norm.std,
            "y_mean": self.y_norm.mean,
            "y_std": self.y_norm.std,
            "weights": np.stack(self.weights, axis=0),
            "metadata_json": np.asarray([json.dumps(metadata or {}, ensure_ascii=False)], dtype=object),
        }
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "RidgeEnsembleWorldModel":
        data = np.load(path, allow_pickle=True)
        model = cls(
            ridge=float(data["ridge"][0]),
            ensemble_size=int(data["ensemble_size"][0]),
            seed=int(data["seed"][0]),
        )
        model.x_norm = Normalizer(mean=np.asarray(data["x_mean"], dtype=float), std=np.asarray(data["x_std"], dtype=float))
        model.y_norm = Normalizer(mean=np.asarray(data["y_mean"], dtype=float), std=np.asarray(data["y_std"], dtype=float))
        model.weights = [np.asarray(weight, dtype=float) for weight in data["weights"]]
        return model


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for idx, name in enumerate(TARGET_FEATURES):
        err = y_pred[:, idx] - y_true[:, idx]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        rows.append({"target": name, "mae": mae, "rmse": rmse})
    return rows
