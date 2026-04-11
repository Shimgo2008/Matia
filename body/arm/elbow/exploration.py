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

from body.arm.elbow import spike as elbow_spike
from body.arm.elbow.muscle import MyoElbowController
from body.arm.elbow.train import evaluate_brain, evaluate_hold_benchmark, evaluate_reach_hold_benchmark_v3, train_step


@dataclass
class ExploreConfig:
    n_trials: int
    n_jobs: int
    train_episodes: int
    eval_repeats: int
    zero_target_weight: float
    objective_profile: str
    bias_gain_min: float
    bias_gain_max: float
    intent_bonus_min: float
    intent_bonus_max: float
    brain_version: str
    seed: int
    model_in: str
    model_out: str
    study_name: str
    storage: str | None
    resume_study: bool
    random_init: bool
    objective_seeds: int
    enable_pruner: bool
    pruner_startup_trials: int
    pruner_warmup_steps: int


def _parse_args() -> ExploreConfig:
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for elbow trainer")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of parallel Optuna jobs (-1 uses all CPU cores)")
    parser.add_argument("--train-episodes", type=int, default=120)
    parser.add_argument("--eval-repeats", type=int, default=3)
    parser.add_argument(
        "--zero-target-weight",
        type=float,
        default=0.8,
        help="Evaluation weight for target 0.0 (other targets stay at 1.0)",
    )
    parser.add_argument(
        "--objective-profile",
        type=str,
        choices=["balanced", "legacy"],
        default="balanced",
        help="Scoring profile: balanced focuses on weak hard targets (1.0, 2.1).",
    )
    parser.add_argument("--bias-gain-min", type=float, default=0.12)
    parser.add_argument("--bias-gain-max", type=float, default=0.40)
    parser.add_argument("--intent-bonus-min", type=float, default=0.01)
    parser.add_argument("--intent-bonus-max", type=float, default=0.18)
    parser.add_argument("--brain-version", type=str, choices=["v2", "v3"], default="v3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-in", type=str, default="best_brain.json")
    parser.add_argument("--model-out", type=str, default="best_optuna_params.json")
    parser.add_argument("--study-name", type=str, default="elbow-bias-search")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL (optional)")
    parser.add_argument(
        "--resume-study",
        action="store_true",
        help="Resume an existing Optuna study (disabled by default to avoid objective-mix).",
    )
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Skip loading --model-in and start each trial from random initialization.",
    )
    parser.add_argument(
        "--objective-seeds",
        type=int,
        default=3,
        help="Number of independent seeds per trial; trial score is averaged across seeds.",
    )
    parser.add_argument(
        "--enable-pruner",
        action="store_true",
        help="Enable MedianPruner with intermediate reports over objective seeds.",
    )
    parser.add_argument("--pruner-startup-trials", type=int, default=6)
    parser.add_argument("--pruner-warmup-steps", type=int, default=1)
    args = parser.parse_args()
    if args.n_jobs == 0 or args.n_jobs < -1:
        parser.error("--n-jobs must be -1 or a positive integer")
    if args.eval_repeats < 1:
        parser.error("--eval-repeats must be >= 1")
    if args.zero_target_weight <= 0.0:
        parser.error("--zero-target-weight must be > 0")
    if args.bias_gain_min >= args.bias_gain_max:
        parser.error("--bias-gain-min must be smaller than --bias-gain-max")
    if args.intent_bonus_min >= args.intent_bonus_max:
        parser.error("--intent-bonus-min must be smaller than --intent-bonus-max")
    if args.objective_seeds < 1:
        parser.error("--objective-seeds must be >= 1")
    if args.pruner_startup_trials < 0:
        parser.error("--pruner-startup-trials must be >= 0")
    if args.pruner_warmup_steps < 0:
        parser.error("--pruner-warmup-steps must be >= 0")
    return ExploreConfig(
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        train_episodes=args.train_episodes,
        eval_repeats=args.eval_repeats,
        zero_target_weight=args.zero_target_weight,
        objective_profile=args.objective_profile,
        bias_gain_min=args.bias_gain_min,
        bias_gain_max=args.bias_gain_max,
        intent_bonus_min=args.intent_bonus_min,
        intent_bonus_max=args.intent_bonus_max,
        brain_version=args.brain_version,
        seed=args.seed,
        model_in=args.model_in,
        model_out=args.model_out,
        study_name=args.study_name,
        storage=args.storage,
        resume_study=args.resume_study,
        random_init=args.random_init,
        objective_seeds=args.objective_seeds,
        enable_pruner=args.enable_pruner,
        pruner_startup_trials=args.pruner_startup_trials,
        pruner_warmup_steps=args.pruner_warmup_steps,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _score_metrics(metrics: dict[str, Any], profile: str) -> float:
    success_rate = float(metrics["success_rate"])
    if profile == "legacy":
        if success_rate < 0.40:
            # Hard gate: reject unstable policies even if a single target hold is high.
            return -100.0 + success_rate

        hold_19 = min(float(metrics["hold_19"]), 10.0)
        hold_21 = float(metrics["hold_21"])
        mean_hold = float(metrics["mean_hold"])
        mean_abs_err = float(metrics["mean_abs_err"])
        return float(4.0 * success_rate + 0.20 * mean_hold + 0.20 * hold_19 + 1.20 * hold_21 - 2.0 * mean_abs_err)

    hold_10 = min(float(metrics["hold_10"]), 10.0)
    hold_19 = min(float(metrics["hold_19"]), 10.0)
    hold_21 = min(float(metrics["hold_21"]), 10.0)
    mean_hold = float(metrics["mean_hold"])
    mean_abs_err = float(metrics["mean_abs_err"])
    err_10 = float(metrics["err_10"])
    err_21 = float(metrics["err_21"])
    first_hit_success = float(metrics.get("first_hit_success", 0.0))
    first_hit_latency = float(metrics.get("first_hit_latency", 600.0))
    post_hit_stability = float(metrics.get("post_hit_stability", 1.0))
    long_hold_success = float(metrics.get("long_hold_success", 0.0))

    # v3 gate: require at least basic reachability first, then shape toward long-hold.
    if first_hit_success < 0.35:
        return -80.0 + first_hit_success

    # Softly penalize unstable hold rather than fully collapsing all trials to same value.
    hold_deficit_penalty = -8.0 * max(0.0, 0.25 - long_hold_success)

    return float(
        2.6 * success_rate
        + 1.4 * first_hit_success
        + 1.2 * long_hold_success
        - 0.006 * first_hit_latency
        + 0.18 * mean_hold
        + 0.65 * hold_10
        + 0.35 * hold_19
        + 0.90 * hold_21
        - 2.2 * mean_abs_err
        - 1.4 * err_10
        - 1.2 * err_21
        - 1.3 * post_hit_stability
        + hold_deficit_penalty
    )


def _run_eval(
    sim: MyoElbowController,
    learner: Any,
    bias_gain: float,
    repeats: int,
    zero_target_weight: float,
    objective_profile: str,
) -> dict[str, float]:
    targets = [0.0, 0.3, 1.0, 1.9, 2.1]
    success_rates: list[float] = []
    mean_holds: list[float] = []
    mean_abs_errs: list[float] = []
    hold_19: list[float] = []
    hold_21: list[float] = []
    hold_10: list[float] = []
    err_10: list[float] = []
    err_21: list[float] = []
    first_hit_successes: list[float] = []
    first_hit_latencies: list[float] = []
    post_hit_stabilities: list[float] = []
    long_hold_successes: list[float] = []

    target_weights = {float(t): 1.0 for t in targets}
    target_weights[0.0] = float(zero_target_weight)
    weight_sum = float(sum(target_weights.values()))
    required_hold = 5

    for _ in range(repeats):
        if objective_profile == "balanced":
            v3_stats = evaluate_reach_hold_benchmark_v3(
                sim,
                learner,
                eval_targets=targets,
                rollout_steps=600,
                tol=0.05,
                required_hold=30,
                bias_gain=bias_gain,
            )
            first_hit_successes.append(float(v3_stats["first_hit_success"]))
            first_hit_latencies.append(float(v3_stats["first_hit_latency"]))
            post_hit_stabilities.append(float(v3_stats["post_hit_stability"]))
            long_hold_successes.append(float(v3_stats["long_hold_success"]))

        hold_stats = evaluate_hold_benchmark(
            sim,
            learner,
            eval_targets=targets,
            rollout_steps=600,
            tol=0.05,
            required_hold=required_hold,
            zero_input_mode=False,
            bias_gain=bias_gain,
        )
        abs_err = evaluate_brain(sim, learner, eval_targets=targets, rollout_steps=250, bias_gain=bias_gain)
        abs_err_10 = evaluate_brain(sim, learner, eval_targets=[1.0], rollout_steps=250, bias_gain=bias_gain)
        abs_err_21 = evaluate_brain(sim, learner, eval_targets=[2.1], rollout_steps=250, bias_gain=bias_gain)
        weighted_hold = 0.0
        weighted_success = 0.0
        for t in targets:
            key = float(t)
            w = target_weights[key]
            hold = float(hold_stats["target_holds"].get(key, 0.0))
            weighted_hold += w * hold
            if hold >= required_hold:
                weighted_success += w

        success_rates.append(weighted_success / weight_sum)
        mean_holds.append(weighted_hold / weight_sum)
        mean_abs_errs.append(float(abs_err))
        err_10.append(float(abs_err_10))
        err_21.append(float(abs_err_21))
        hold_10.append(float(hold_stats["target_holds"].get(1.0, 0)))
        hold_19.append(float(hold_stats["target_holds"].get(1.9, 0)))
        hold_21.append(float(hold_stats["target_holds"].get(2.1, 0)))

    out = {
        "success_rate": float(np.mean(success_rates)),
        "mean_hold": float(np.mean(mean_holds)),
        "mean_abs_err": float(np.mean(mean_abs_errs)),
        "err_10": float(np.mean(err_10)),
        "err_21": float(np.mean(err_21)),
        "hold_10": float(np.mean(hold_10)),
        "hold_19": float(np.mean(hold_19)),
        "hold_21": float(np.mean(hold_21)),
    }
    if objective_profile == "balanced":
        out["first_hit_success"] = float(np.mean(first_hit_successes)) if first_hit_successes else 0.0
        out["first_hit_latency"] = float(np.mean(first_hit_latencies)) if first_hit_latencies else 600.0
        out["post_hit_stability"] = float(np.mean(post_hit_stabilities)) if post_hit_stabilities else 1.0
        out["long_hold_success"] = float(np.mean(long_hold_successes)) if long_hold_successes else 0.0
    return out


def main() -> None:
    cfg = _parse_args()
    _set_seed(cfg.seed)

    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner = (
        optuna.pruners.MedianPruner(
            n_startup_trials=cfg.pruner_startup_trials,
            n_warmup_steps=cfg.pruner_warmup_steps,
        )
        if cfg.enable_pruner
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name=cfg.study_name,
        storage=cfg.storage,
        load_if_exists=cfg.resume_study,
    )

    def objective(trial: optuna.Trial) -> float:
        bias_gain = trial.suggest_float("bias_gain", cfg.bias_gain_min, cfg.bias_gain_max)
        intent_bonus_weight = trial.suggest_float(
            "intent_bonus_weight", cfg.intent_bonus_min, cfg.intent_bonus_max
        )

        learner_cls_name = "MyoSpikeLearnerV3" if cfg.brain_version == "v3" else "MyoSpikeLearner"
        learner_cls = getattr(elbow_spike, learner_cls_name, None)
        if learner_cls is None:
            raise RuntimeError(f"Learner class not found: {learner_cls_name}")

        scores: list[float] = []
        metrics_accum: dict[str, float] = {}
        trial_base_seed = cfg.seed + (trial.number * 1000)

        for seed_idx in range(cfg.objective_seeds):
            run_seed = trial_base_seed + seed_idx
            _set_seed(run_seed)

            sim = MyoElbowController()
            learner = learner_cls(num_muscles=6)
            if not cfg.random_init:
                if not os.path.exists(cfg.model_in):
                    raise FileNotFoundError(
                        f"Initial model file not found: {cfg.model_in}. "
                        "Use --random-init to skip model loading."
                    )
                learner.load_brain(cfg.model_in)

            try:
                # Keep trial logs compact; Optuna summary contains the objective value.
                with contextlib.redirect_stdout(io.StringIO()):
                    train_step(
                        sim,
                        learner,
                        total_episodes=cfg.train_episodes,
                        bias_gain=bias_gain,
                        intent_bonus_weight=intent_bonus_weight,
                        save_final_path=None,
                        save_best_path=None,
                    )

                metrics = _run_eval(
                    sim,
                    learner,
                    bias_gain=bias_gain,
                    repeats=cfg.eval_repeats,
                    zero_target_weight=cfg.zero_target_weight,
                    objective_profile=cfg.objective_profile,
                )
                score = _score_metrics(metrics, profile=cfg.objective_profile)
                scores.append(float(score))
                for key, value in metrics.items():
                    metrics_accum[key] = metrics_accum.get(key, 0.0) + float(value)

                running_score = float(np.mean(scores))
                trial.report(running_score, step=seed_idx)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()
            finally:
                sim.close()

        metrics_mean = {k: float(v / max(1, cfg.objective_seeds)) for k, v in metrics_accum.items()}
        trial.set_user_attr("metrics", metrics_mean)
        trial.set_user_attr("objective_seeds", cfg.objective_seeds)
        return float(np.mean(scores))

    study.optimize(objective, n_trials=cfg.n_trials, n_jobs=cfg.n_jobs)

    best = {
        "study_name": cfg.study_name,
        "n_trials": cfg.n_trials,
        "n_jobs": cfg.n_jobs,
        "total_trials": len(study.trials),
        "train_episodes": cfg.train_episodes,
        "eval_repeats": cfg.eval_repeats,
        "objective_seeds": cfg.objective_seeds,
        "enable_pruner": cfg.enable_pruner,
        "pruner_startup_trials": cfg.pruner_startup_trials,
        "pruner_warmup_steps": cfg.pruner_warmup_steps,
        "zero_target_weight": cfg.zero_target_weight,
        "objective_profile": cfg.objective_profile,
        "brain_version": cfg.brain_version,
        "search_space": {
            "bias_gain": [cfg.bias_gain_min, cfg.bias_gain_max],
            "intent_bonus_weight": [cfg.intent_bonus_min, cfg.intent_bonus_max],
        },
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_metrics": study.best_trial.user_attrs.get("metrics", {}),
        "resume_study": cfg.resume_study,
        "random_init": cfg.random_init,
    }
    with open(cfg.model_out, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)
    print(json.dumps(best, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
