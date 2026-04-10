from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna

if __package__ in (None, ""):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from body.arm.elbow.muscle import MyoElbowController
from body.arm.elbow.spike import MyoSpikeLearner
from body.arm.elbow.train import evaluate_brain, evaluate_hold_benchmark, train_step


@dataclass
class ExploreConfig:
    n_trials: int
    train_episodes: int
    eval_repeats: int
    seed: int
    model_in: str
    model_out: str
    study_name: str
    storage: str | None


def _parse_args() -> ExploreConfig:
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for elbow trainer")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--train-episodes", type=int, default=120)
    parser.add_argument("--eval-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-in", type=str, default="best_brain.json")
    parser.add_argument("--model-out", type=str, default="best_optuna_params.json")
    parser.add_argument("--study-name", type=str, default="elbow-bias-search")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL (optional)")
    args = parser.parse_args()
    return ExploreConfig(
        n_trials=args.n_trials,
        train_episodes=args.train_episodes,
        eval_repeats=args.eval_repeats,
        seed=args.seed,
        model_in=args.model_in,
        model_out=args.model_out,
        study_name=args.study_name,
        storage=args.storage,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _score_metrics(metrics: dict[str, Any]) -> float:
    # High-angle targets (1.9, 2.1) are weighted more heavily.
    success_rate = float(metrics["success_rate"])
    if success_rate < 0.40:
        # Hard gate: reject unstable policies even if a single target hold is high.
        return -100.0 + success_rate

    hold_19 = min(float(metrics["hold_19"]), 10.0)
    hold_21 = float(metrics["hold_21"])
    mean_hold = float(metrics["mean_hold"])
    mean_abs_err = float(metrics["mean_abs_err"])

    return float(4.0 * success_rate + 0.20 * mean_hold + 0.20 * hold_19 + 1.20 * hold_21 - 2.0 * mean_abs_err)


def _run_eval(sim: MyoElbowController, learner: MyoSpikeLearner, bias_gain: float, repeats: int) -> dict[str, float]:
    targets = [0.0, 0.3, 1.0, 1.9, 2.1]
    success_rates: list[float] = []
    mean_holds: list[float] = []
    mean_abs_errs: list[float] = []
    hold_19: list[float] = []
    hold_21: list[float] = []

    for _ in range(repeats):
        hold_stats = evaluate_hold_benchmark(
            sim,
            learner,
            eval_targets=targets,
            rollout_steps=600,
            tol=0.05,
            required_hold=5,
            zero_input_mode=False,
            bias_gain=bias_gain,
        )
        abs_err = evaluate_brain(sim, learner, eval_targets=targets, rollout_steps=250, bias_gain=bias_gain)
        success_rates.append(float(hold_stats["success_rate"]))
        mean_holds.append(float(hold_stats["mean_hold"]))
        mean_abs_errs.append(float(abs_err))
        hold_19.append(float(hold_stats["target_holds"].get(1.9, 0)))
        hold_21.append(float(hold_stats["target_holds"].get(2.1, 0)))

    return {
        "success_rate": float(np.mean(success_rates)),
        "mean_hold": float(np.mean(mean_holds)),
        "mean_abs_err": float(np.mean(mean_abs_errs)),
        "hold_19": float(np.mean(hold_19)),
        "hold_21": float(np.mean(hold_21)),
    }


def main() -> None:
    cfg = _parse_args()
    _set_seed(cfg.seed)

    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=cfg.study_name,
        storage=cfg.storage,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        bias_gain = trial.suggest_float("bias_gain", 0.10, 0.40)
        intent_bonus_weight = trial.suggest_float("intent_bonus_weight", 0.01, 0.15)

        sim = MyoElbowController()
        learner = MyoSpikeLearner(num_muscles=6)
        try:
            learner.load_brain(cfg.model_in)
        except Exception:
            pass

        try:
            # Keep trial logs compact; Optuna summary contains the objective value.
            with contextlib.redirect_stdout(io.StringIO()):
                train_step(
                    sim,
                    learner,
                    total_episodes=cfg.train_episodes,
                    bias_gain=bias_gain,
                    intent_bonus_weight=intent_bonus_weight,
                )

            metrics = _run_eval(sim, learner, bias_gain=bias_gain, repeats=cfg.eval_repeats)
            score = _score_metrics(metrics)
            trial.set_user_attr("metrics", metrics)
            return score
        finally:
            sim.close()

    study.optimize(objective, n_trials=cfg.n_trials)

    best = {
        "study_name": cfg.study_name,
        "n_trials": cfg.n_trials,
        "train_episodes": cfg.train_episodes,
        "eval_repeats": cfg.eval_repeats,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_metrics": study.best_trial.user_attrs.get("metrics", {}),
    }
    with open(cfg.model_out, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)
    print(json.dumps(best, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
