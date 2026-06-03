from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable
import copy

import numpy as np
import pandas as pd

from env.simulator import UAVSecurityEnv
from models.world_model import target_from_info, vectorize_action, vectorize_observation, feature_names, TARGET_FEATURES
from policies.decoupled import DecoupledController
from policies.greedy_joint import GreedyJointController
from policies.random_budgeted import RandomBudgetedController
from policies.rollout_joint import RolloutJointController
from policies.sca_baseline import SuccessiveApproximationController


def make_controller(cfg: Dict[str, Any], method: str):
    if method == "decoupled":
        return DecoupledController(cfg, sync_rule="periodic")
    if method == "random_budgeted":
        return RandomBudgetedController(cfg)
    if method == "rollout_fixed_periodic":
        fixed_cfg = copy.deepcopy(cfg)
        fixed_cfg.setdefault("control", {})
        fixed_cfg["control"]["rollout_fixed_sync_rule"] = "periodic"
        fixed_cfg["control"]["rollout_fixed_sync_periodic_k"] = int(fixed_cfg["sync"].get("periodic_k", 1))
        return RolloutJointController(fixed_cfg, use_oracle_state=False)
    if method == "rollout_no_sync":
        fixed_cfg = copy.deepcopy(cfg)
        fixed_cfg.setdefault("control", {})
        fixed_cfg["control"]["rollout_fixed_sync_rule"] = "never"
        return RolloutJointController(fixed_cfg, use_oracle_state=False)
    if method == "rollout_joint":
        return RolloutJointController(cfg, use_oracle_state=False)
    if method == "oracle_sync":
        return RolloutJointController(cfg, use_oracle_state=True)
    if method == "sca_twin":
        return SuccessiveApproximationController(cfg, use_oracle_state=False)
    if method == "sca_oracle":
        return SuccessiveApproximationController(cfg, use_oracle_state=True)
    return GreedyJointController(cfg)


def controller_action(controller: Any, method: str, env: UAVSecurityEnv, obs: Dict[str, Any]) -> Dict[str, Any]:
    if method in {
        "decoupled",
        "random_budgeted",
        "rollout_fixed_periodic",
        "rollout_no_sync",
        "rollout_joint",
        "oracle_sync",
        "sca_twin",
        "sca_oracle",
    }:
        return controller.act(env, obs)
    if method == "myopic_greedy_no_sync":
        return controller.act(env, obs, sync_method="none")
    return controller.act(env, obs, sync_method=method)


def collect_world_model_rows(
    cfg: Dict[str, Any],
    *,
    scenario: str,
    methods: Iterable[str],
    seeds: Iterable[int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    names = feature_names(cfg)
    for seed in seeds:
        for method in methods:
            run_cfg = copy.deepcopy(cfg)
            run_cfg["seed"] = int(seed)
            if method == "no_twin":
                run_cfg.setdefault("twin", {})
                run_cfg["twin"]["prediction_enabled"] = False
            env = UAVSecurityEnv(run_cfg)
            obs = env.reset(seed=int(seed))
            controller = make_controller(run_cfg, "rollout_joint" if method == "no_twin" else method)
            done = False
            while not done:
                action = controller_action(controller, "rollout_joint" if method == "no_twin" else method, env, obs)
                x = np.concatenate([vectorize_observation(obs, run_cfg), vectorize_action(action, run_cfg)])
                result = env.step(action)
                y = target_from_info(result.info)
                row = {
                    "scenario": scenario,
                    "method": method,
                    "seed": int(seed),
                    "slot": int(result.info["slot"]),
                }
                row.update({f"x_{name}": float(value) for name, value in zip(names, x)})
                row.update({f"y_{name}": float(value) for name, value in zip(TARGET_FEATURES, y)})
                rows.append(row)
                obs = result.observation
                done = result.done
            print(f"[done] world-model-data scenario={scenario} method={method} seed={seed}", flush=True)
    return pd.DataFrame(rows)


def load_feature_target_arrays(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    df = pd.read_csv(csv_path)
    x_cols = [col for col in df.columns if col.startswith("x_")]
    y_cols = [col for col in df.columns if col.startswith("y_")]
    return (
        df[x_cols].to_numpy(dtype=float),
        df[y_cols].to_numpy(dtype=float),
        x_cols,
        y_cols,
    )
