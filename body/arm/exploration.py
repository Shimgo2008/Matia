from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna

if __package__ in (None, ""):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from body.arm.train import ArmTrainConfig, train_step


@dataclass
class ExploreConfig:
    n_trials: int
    n_jobs: int
    train_episodes: int
    rollout_steps: int
    objective_seeds: int
    seed: int
    model_out: str
    residual_scale_min: float
    residual_scale_max: float
    eval_progress_min: float
    eval_progress_max: float
    reach_gain_min: float
    reach_gain_max: float
    target_step_clip_min: float
    target_step_clip_max: float
    enable_pruner: bool
    pruner_startup_trials: int
    pruner_warmup_steps: int


def _parse_args() -> ExploreConfig:
    parser = argparse.ArgumentParser(description="Optuna search for Arm 2DoF IK+SNN PoC")
    parser.add_argument("--n-trials", type=int, default=16)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--rollout-steps", type=int, default=240)
    parser.add_argument("--objective-seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-out", type=str, default="best_optuna_params.json")
    parser.add_argument("--residual-scale-min", type=float, default=0.10)
    parser.add_argument("--residual-scale-max", type=float, default=0.35)
    parser.add_argument("--eval-progress-min", type=float, default=0.45)
    parser.add_argument("--eval-progress-max", type=float, default=0.80)
    parser.add_argument("--reach-gain-min", type=float, default=0.15)
    parser.add_argument("--reach-gain-max", type=float, default=0.80)
    parser.add_argument("--target-step-clip-min", type=float, default=0.05)
    parser.add_argument("--target-step-clip-max", type=float, default=0.25)
    parser.add_argument("--enable-pruner", action="store_true")
    parser.add_argument("--pruner-startup-trials", type=int, default=4)
    parser.add_argument("--pruner-warmup-steps", type=int, default=1)
    args = parser.parse_args()
    return ExploreConfig(
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        train_episodes=args.train_episodes,
        rollout_steps=args.rollout_steps,
        objective_seeds=args.objective_seeds,
        seed=args.seed,
        model_out=args.model_out,
        residual_scale_min=args.residual_scale_min,
        residual_scale_max=args.residual_scale_max,
        eval_progress_min=args.eval_progress_min,
        eval_progress_max=args.eval_progress_max,
        reach_gain_min=args.reach_gain_min,
        reach_gain_max=args.reach_gain_max,
        target_step_clip_min=args.target_step_clip_min,
        target_step_clip_max=args.target_step_clip_max,
        enable_pruner=args.enable_pruner,
        pruner_startup_trials=args.pruner_startup_trials,
        pruner_warmup_steps=args.pruner_warmup_steps,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _score(metrics: dict[str, Any]) -> float:
    return float(
        3.2 * float(metrics["ee_success_rate"])
        + 2.3 * float(metrics["ee_hold_success"])
        - 0.006 * float(metrics["ee_first_hit_latency"])
        - 1.3 * float(metrics["joint_tracking_error"])
        - 0.2 * float(metrics["energy_proxy"])
    )


def _objective(cfg: ExploreConfig):
    def objective(trial: optuna.Trial) -> float:
        bias_gain = trial.suggest_float("bias_gain", 0.05, 0.35)
        intent_bonus = trial.suggest_float("intent_bonus", 0.00, 0.20)
        lambda_early = trial.suggest_float("lambda_early", 0.05, 0.35)
        lambda_mid = trial.suggest_float("lambda_mid", 0.25, 0.65)
        lambda_late = trial.suggest_float("lambda_late", 0.50, 0.95)
        hand_weight = trial.suggest_float("hand_weight", 0.6, 1.8)
        elbow_weight = trial.suggest_float("elbow_weight", 0.05, 0.8)
        yaw_mix = trial.suggest_float("yaw_mix", 0.10, 0.60)
        pitch_mix = trial.suggest_float("pitch_mix", 0.20, 0.90)
        roll_mix = trial.suggest_float("roll_mix", 0.05, 0.55)
        residual_scale = trial.suggest_float("residual_scale", cfg.residual_scale_min, cfg.residual_scale_max)
        eval_progress = trial.suggest_float("eval_progress", cfg.eval_progress_min, cfg.eval_progress_max)
        reach_gain = trial.suggest_float("reach_gain", cfg.reach_gain_min, cfg.reach_gain_max)
        target_step_clip = trial.suggest_float("target_step_clip", cfg.target_step_clip_min, cfg.target_step_clip_max)
        teacher_until_progress = trial.suggest_float("teacher_until_progress", 0.35, 0.85)
        teacher_lr = trial.suggest_float("teacher_lr", 0.003, 0.02)
        ik_fade_start = trial.suggest_float("ik_fade_start", 0.05, 0.45)
        ik_fade_end = trial.suggest_float("ik_fade_end", 0.60, 0.98)

        if ik_fade_end <= ik_fade_start:
            return -1000.0

        if not (lambda_early <= lambda_mid <= lambda_late):
            return -1000.0

        trial_scores: list[float] = []
        for seed_idx in range(cfg.objective_seeds):
            run_seed = cfg.seed + trial.number * 31 + seed_idx
            train_cfg = ArmTrainConfig(
                env_id="myoArmReachFixed-v0",
                seed=run_seed,
                episodes=cfg.train_episodes,
                rollout_steps=cfg.rollout_steps,
                save_final_path=None,
                save_best_path=None,
            )
            metrics = train_step(
                train_cfg,
                bias_gain=bias_gain,
                intent_bonus=intent_bonus,
                lambda_early=lambda_early,
                lambda_mid=lambda_mid,
                lambda_late=lambda_late,
                hand_weight=hand_weight,
                elbow_weight=elbow_weight,
                yaw_mix=yaw_mix,
                pitch_mix=pitch_mix,
                roll_mix=roll_mix,
                residual_scale=residual_scale,
                eval_progress=eval_progress,
                reach_gain=reach_gain,
                target_step_clip=target_step_clip,
                teacher_supervised=True,
                teacher_until_progress=teacher_until_progress,
                teacher_lr=teacher_lr,
                ik_fade_start=ik_fade_start,
                ik_fade_end=ik_fade_end,
                eval_ik_assist=False,
            )
            score = _score(metrics)
            trial_scores.append(score)

            partial = float(np.mean(trial_scores))
            trial.report(partial, step=seed_idx)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        final_score = float(np.mean(trial_scores))
        trial.set_user_attr("mean_score", final_score)
        trial.set_user_attr("std_score", float(np.std(trial_scores)))
        return final_score

    return objective


def main() -> None:
    cfg = _parse_args()
    _set_seed(cfg.seed)

    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner: optuna.pruners.BasePruner
    if cfg.enable_pruner:
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=cfg.pruner_startup_trials,
            n_warmup_steps=cfg.pruner_warmup_steps,
        )
    else:
        pruner = optuna.pruners.NopPruner()

    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(_objective(cfg), n_trials=cfg.n_trials, n_jobs=cfg.n_jobs)

    best = {
        "best_value": float(study.best_value),
        "best_params": study.best_params,
        "best_attrs": study.best_trial.user_attrs,
        "search_space": {
            "residual_scale": [cfg.residual_scale_min, cfg.residual_scale_max],
            "eval_progress": [cfg.eval_progress_min, cfg.eval_progress_max],
            "reach_gain": [cfg.reach_gain_min, cfg.reach_gain_max],
            "target_step_clip": [cfg.target_step_clip_min, cfg.target_step_clip_max],
        },
    }
    with open(cfg.model_out, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    print("[arm-explore] done")
    print(f"[arm-explore] best_value={best['best_value']:.6f}")
    print(f"[arm-explore] params={best['best_params']}")


if __name__ == "__main__":
    main()
