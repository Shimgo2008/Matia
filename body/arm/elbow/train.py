# train.py

from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

import numpy as np
import argparse
from tqdm import tqdm
from body.arm.elbow.muscle import MyoElbowController
from body.arm.elbow import spike as elbow_spike
from typing import Any, Sequence
from snn import train_common as common


HOLD_TOL_SCHEDULE = {
    0.00: 0.08,
    0.20: 0.06,
    0.45: 0.05,
    0.65: 0.04,
    0.80: 0.03,
    0.92: 0.025,
    0.97: 0.02,
}

HARD_TARGETS = [0.0, 0.3, 0.8, 1.0, 1.2, 1.6, 1.9, 2.1]
PRIORITY_HARD_TARGETS = {0.3, 1.0, 1.9, 2.1}

PHASE_ENTER_GAIN = 1.8
PHASE_EXIT_GAIN = 2.8
MAX_WEIGHT_RATIO = 4.5
SPIKE_COST_GAIN = 0.8
SPIKE_COST_HOLD_MULT = 0.7


def _get_angle(env: Any) -> float:
    return common.get_angle(env)


def _advance_angle_state(curr_angle: float, new_angle: float, dt: float) -> tuple[float, float]:
    return common.advance_angle_state(curr_angle, new_angle, dt)


def _randomize_initial_pose(sim: Any, progress: float = 1.0) -> None:
    common.randomize_initial_pose(sim, progress=progress)


def _sample_target(progress: float, failure_weights: np.ndarray | None = None) -> float:
    return common.sample_target(
        progress,
        hard_targets=HARD_TARGETS,
        priority_hard_targets=PRIORITY_HARD_TARGETS,
        failure_weights=failure_weights,
    )


def _nearest_hard_target(target: float) -> float:
    return common.nearest_hard_target(target, hard_targets=HARD_TARGETS)


def _target_failure_boost(target_bucket: float, current_target: float | None = None) -> float:
    if current_target is not None and abs(float(current_target) - 0.3) <= 0.15:
        return 1.8
    if current_target is not None and abs(float(current_target) - 1.0) <= 0.18:
        return 2.0
    if abs(float(target_bucket) - 1.9) <= 0.12:
        return 2.2
    if abs(float(target_bucket) - 2.1) <= 0.12:
        return 3.2
    return 1.0


def _build_failure_weights(target_failure_counts: dict[float, float]) -> np.ndarray:
    return common.build_failure_weights(
        target_failure_counts,
        hard_targets=HARD_TARGETS,
        max_weight_ratio=MAX_WEIGHT_RATIO,
    )


def _teacher_policy_spikes(brain: Any, target: float, angle: float, velocity: float) -> np.ndarray:
    """PD教師を6筋の二値スパイクに写像する"""
    err = target - angle
    u = 3.0 * err - 0.45 * velocity

    spikes = np.zeros(brain.num_muscles, dtype=float)
    # u > 0 は屈筋側、u < 0 は伸筋側を使う
    if u >= 0.02:
        amp = np.clip(abs(u), 0.0, 1.0)
        spikes[brain.FLEXORS] = 1.0 if amp > 0.12 else 0.0
    elif u <= -0.02:
        amp = np.clip(abs(u), 0.0, 1.0)
        spikes[brain.EXTENSORS] = 1.0 if amp > 0.12 else 0.0
    return spikes


def _policy_spikes(
    sim: Any,
    brain: Any,
    target: float,
    curr_angle: float,
    curr_vel: float,
    hold_mode: bool,
    tol: float,
    bias_gain: float = 0.0,
) -> tuple[np.ndarray, bool, dict[str, Any], np.ndarray]:
    spikes, hold_mode, intent, snn_spikes = sim.command_spikes(
        brain=brain,
        target_angle=float(target),
        current_angle=curr_angle,
        current_vel=curr_vel,
        hold_mode=hold_mode,
        hold_enter=max(0.06, 2.0 * tol),
        hold_exit=max(0.12, 4.0 * tol),
        bias_gain=bias_gain,
    )
    return spikes, hold_mode, intent, snn_spikes


def pretrain_with_teacher(sim: Any, brain: Any, episodes: int = 120, steps: int = 180) -> None:
    """RL前に教師ありで到達・減速の初期方策を作る"""
    for ep in range(episodes):
        progress = ep / float(max(1, episodes - 1))
        target = _sample_target(progress)

        sim.env.reset()
        sim.reset_episode_state()
        _randomize_initial_pose(sim, progress=progress)
        brain.reset_dynamics(reset_traces=False)
        brain.set_target(target)

        curr_angle = _get_angle(sim.env)
        curr_vel = 0.0
        dt = sim.dt

        for _ in range(steps):
            teacher_spikes = _teacher_policy_spikes(brain, target, curr_angle, curr_vel)
            brain.supervised_update(curr_angle, curr_vel, teacher_spikes, lr=0.02)

            sim.step(teacher_spikes)
            new_angle = _get_angle(sim.env)
            curr_angle, curr_vel = _advance_angle_state(curr_angle, new_angle, dt)


def _schedule_value(progress: float, schedule: dict[float, float]) -> float:
    return common.schedule_value(progress, schedule)


def _v3_required_hold_steps(progress: float) -> int:
    if progress < 0.35:
        return 10
    if progress < 0.75:
        return 20
    return 30


def _v3_effective_bias_gain(base_bias_gain: float, progress: float) -> float:
    floor = min(0.04, 0.25 * float(base_bias_gain))
    decayed = float(base_bias_gain) * (1.0 - 0.85 * progress)
    return float(max(floor, decayed))


def evaluate_brain(
    sim: Any,
    brain: Any,
    eval_targets: Sequence[float] | None = None,
    rollout_steps: int = 250,
    bias_gain: float = 0.0,
) -> float:
    targets = np.linspace(0.0, 2.1, 9) if eval_targets is None else eval_targets

    abs_errors = []
    dt = sim.dt
    for target in targets:
        sim.env.reset()
        sim.reset_episode_state()
        _randomize_initial_pose(sim, progress=1.0)
        brain.reset_dynamics(reset_traces=False)
        brain.set_target(float(target))
        curr_angle = _get_angle(sim.env)
        curr_vel = 0.0
        hold_mode = False
        tol_eval = 0.05

        for _ in range(rollout_steps):
            spikes, hold_mode, _, _ = _policy_spikes(
                sim,
                brain,
                target,
                curr_angle,
                curr_vel,
                hold_mode,
                tol_eval,
                bias_gain=bias_gain,
            )
            sim.step(spikes)
            new_angle = _get_angle(sim.env)
            curr_angle, curr_vel = _advance_angle_state(curr_angle, new_angle, dt)

        abs_errors.append(abs(float(target) - curr_angle))

    return float(np.mean(abs_errors))


def evaluate_hold_benchmark(
    sim: Any,
    brain: Any,
    eval_targets: Sequence[float] | None = None,
    rollout_steps: int = 300,
    tol: float = 0.05,
    required_hold: int = 5,
    zero_input_mode: bool = False,
    bias_gain: float = 0.0,
) -> dict[str, Any]:
    targets = np.linspace(0.0, 2.1, 9) if eval_targets is None else eval_targets

    max_holds = []
    success = 0
    dt = sim.dt
    target_holds = {}

    for target in targets:
        sim.env.reset()
        sim.reset_episode_state()
        _randomize_initial_pose(sim, progress=1.0)
        brain.reset_dynamics(reset_traces=False)
        brain.set_target(float(target))

        curr_angle = _get_angle(sim.env)
        curr_vel = 0.0
        run_hold = 0
        best_hold = 0
        hold_mode = False

        for _ in range(rollout_steps):
            if zero_input_mode:
                spikes = np.zeros(brain.num_muscles, dtype=float)
            else:
                spikes, hold_mode, _, _ = _policy_spikes(
                    sim,
                    brain,
                    target,
                    curr_angle,
                    curr_vel,
                    hold_mode,
                    tol,
                    bias_gain=bias_gain,
                )
            sim.step(spikes)

            new_angle = _get_angle(sim.env)
            curr_angle, curr_vel = _advance_angle_state(curr_angle, new_angle, dt)

            if abs(float(target) - curr_angle) < tol:
                run_hold += 1
                best_hold = max(best_hold, run_hold)
            else:
                run_hold = 0

        max_holds.append(best_hold)
        target_holds[float(target)] = int(best_hold)
        if best_hold >= required_hold:
            success += 1

    return {
        "mean_hold": float(np.mean(max_holds)),
        "max_hold": int(np.max(max_holds)),
        "success_rate": float(success / len(targets)),
        "target_holds": target_holds,
    }


def evaluate_reach_hold_benchmark_v3(
    sim: Any,
    brain: Any,
    eval_targets: Sequence[float] | None = None,
    rollout_steps: int = 600,
    tol: float = 0.05,
    required_hold: int = 30,
    bias_gain: float = 0.0,
) -> dict[str, Any]:
    targets = np.linspace(0.0, 2.1, 9) if eval_targets is None else eval_targets

    dt = sim.dt
    first_hit_success_count = 0
    long_hold_success_count = 0
    first_hit_latencies: list[float] = []
    post_hit_stabilities: list[float] = []
    per_target: dict[float, dict[str, float | bool]] = {}

    for target in targets:
        sim.env.reset()
        sim.reset_episode_state()
        _randomize_initial_pose(sim, progress=1.0)
        brain.reset_dynamics(reset_traces=False)
        brain.set_target(float(target))

        curr_angle = _get_angle(sim.env)
        curr_vel = 0.0
        hold_mode = False
        hit_step: int | None = None
        run_hold = 0
        best_hold = 0
        post_hit_abs_errs: list[float] = []

        for step in range(rollout_steps):
            spikes, hold_mode, _, _ = _policy_spikes(
                sim,
                brain,
                target,
                curr_angle,
                curr_vel,
                hold_mode,
                tol,
                bias_gain=bias_gain,
            )
            sim.step(spikes)

            new_angle = _get_angle(sim.env)
            curr_angle, curr_vel = _advance_angle_state(curr_angle, new_angle, dt)
            dist = abs(float(target) - curr_angle)

            if dist < tol:
                if hit_step is None:
                    hit_step = step
                run_hold += 1
                best_hold = max(best_hold, run_hold)
            else:
                run_hold = 0

            if hit_step is not None and step >= hit_step:
                post_hit_abs_errs.append(dist)

        if hit_step is not None:
            first_hit_success_count += 1
            first_hit_latencies.append(float(hit_step))
            if post_hit_abs_errs:
                post_hit_stabilities.append(float(np.mean(post_hit_abs_errs)))
        else:
            first_hit_latencies.append(float(rollout_steps))
            post_hit_stabilities.append(float(tol * 3.0))

        if best_hold >= required_hold:
            long_hold_success_count += 1

        per_target[float(target)] = {
            "first_hit": hit_step is not None,
            "first_hit_step": float(hit_step if hit_step is not None else rollout_steps),
            "best_hold": float(best_hold),
            "post_hit_stability": float(np.mean(post_hit_abs_errs)) if post_hit_abs_errs else float(tol * 3.0),
        }

    return {
        "first_hit_success": float(first_hit_success_count / len(targets)),
        "first_hit_latency": float(np.mean(first_hit_latencies)),
        "post_hit_stability": float(np.mean(post_hit_stabilities)),
        "long_hold_success": float(long_hold_success_count / len(targets)),
        "per_target": per_target,
    }


def train_step(
    sim: Any,
    brain: Any,
    total_episodes: int = 800,
    bias_gain: float = 0.20,
    intent_bonus_weight: float = 0.05,
    save_final_path: str | None = "final_brain.json",
    save_best_path: str | None = "best_brain.json",
) -> None:
    use_v3 = bool(getattr(brain, "is_v3", False))
    best_eval_error = float("inf")
    best_hold_success = 0.0
    best_active_gain = 0.0
    best_v3_score = float("-inf")

    print("[pretrain] teacher-guided bootstrap start")
    pretrain_with_teacher(sim, brain, episodes=120, steps=180)
    print("[pretrain] done")

    baseline_err = evaluate_brain(sim, brain, bias_gain=0.0)
    baseline_tol = _schedule_value(0.0, HOLD_TOL_SCHEDULE)
    baseline_hold = evaluate_hold_benchmark(sim, brain, tol=baseline_tol, required_hold=5, zero_input_mode=False, bias_gain=0.0)
    baseline_passive_hold = evaluate_hold_benchmark(sim, brain, tol=baseline_tol, required_hold=5, zero_input_mode=True, bias_gain=0.0)
    print(
        "[benchmark] baseline "
        f"eval_err={baseline_err:.3f} "
        f"mean_hold={baseline_hold['mean_hold']:.2f} "
        f"max_hold={baseline_hold['max_hold']} "
        f"success={baseline_hold['success_rate']:.2%} "
        f"passive_mean={baseline_passive_hold['mean_hold']:.2f}"
    )

    pbar_ep = tqdm(range(total_episodes), desc="Robust Random Training")
    dt = sim.dt
    required_hold_train_base = 10
    warmup_episodes = max(20, total_episodes // 8)
    target_failure_counts = {float(t): 0.0 for t in HARD_TARGETS}

    for ep in pbar_ep:
        progress = ep / float(max(1, total_episodes - 1))
        if ep < warmup_episodes:
            failure_weights = None
        else:
            failure_weights = _build_failure_weights(target_failure_counts)
        current_target = _sample_target(progress, failure_weights=failure_weights)

        sim.env.reset()
        sim.reset_episode_state()
        _randomize_initial_pose(sim, progress=progress)
        brain.reset_dynamics(reset_traces=False)
        brain.set_target(current_target)
        curr_angle = _get_angle(sim.env)
        curr_vel = 0.0

        total_ep_reward = 0

        consecutive_hold_steps = 0
        max_hold_steps = 0
        last_spikes = np.zeros(brain.num_muscles, dtype=float)

        hold_tolerance = _schedule_value(progress, HOLD_TOL_SCHEDULE)
        required_hold_train_ep = _v3_required_hold_steps(progress) if use_v3 else required_hold_train_base
        eval_bias_gain = _v3_effective_bias_gain(bias_gain, progress) if use_v3 else bias_gain
        target_bucket = float(_nearest_hard_target(current_target))
        passive_hold_ref = float(baseline_passive_hold["target_holds"].get(target_bucket, 0))
        is_passive_dominant_target = target_bucket <= 0.1 or passive_hold_ref >= required_hold_train_ep
        is_zero_target = target_bucket <= 0.1
        if is_zero_target:
            progress_reward_gain = 1.0
            hold_reward_gain = 0.30
        elif abs(current_target - 1.0) <= 0.18 or target_bucket in PRIORITY_HARD_TARGETS:
            progress_reward_gain = 1.45
            hold_reward_gain = 1.0
        elif is_passive_dominant_target:
            progress_reward_gain = 1.1
            hold_reward_gain = 0.50
        else:
            progress_reward_gain = 1.30
            hold_reward_gain = 1.0
        prev_dist = abs(current_target - curr_angle)
        control_phase = "reach"
        enter_tol = max(0.05, PHASE_ENTER_GAIN * hold_tolerance)
        exit_tol = max(0.08, PHASE_EXIT_GAIN * hold_tolerance)
        episode_priority_target = (abs(current_target - 1.0) <= 0.20) or (target_bucket in PRIORITY_HARD_TARGETS)
        hold_mode = False
        intent_match_steps = 0
        total_steps = 0
        hit_registered = False
        first_hit_step: int | None = None
        post_hit_drift_sum = 0.0
        post_hit_steps = 0
        prev_signed_error = current_target - curr_angle

        for t in range(400):
            spikes, hold_mode, intent, snn_spikes = _policy_spikes(
                sim,
                brain,
                current_target,
                curr_angle,
                curr_vel,
                hold_mode,
                hold_tolerance,
                bias_gain=eval_bias_gain,
            )
            # Learn from the actual command sent to the plant (assist-mixed), not raw SNN only.
            learning_spikes = np.asarray(spikes, dtype=float)
            last_spikes = learning_spikes
            sim.step(spikes)

            new_angle = _get_angle(sim.env)
            _, next_vel = _advance_angle_state(curr_angle, new_angle, dt)
            curr_vel = next_vel
            dist = abs(current_target - new_angle)
            progress_reward = 4.0 * (prev_dist - dist)
            prev_dist = dist

            if control_phase == "reach":
                if dist < enter_tol and abs(curr_vel) < 0.35:
                    control_phase = "hold"
            else:
                if dist > exit_tol:
                    control_phase = "reach"

            signed_error = current_target - new_angle
            overshoot_event = (prev_signed_error * signed_error) < 0.0 and abs(signed_error) > 0.5 * hold_tolerance

            # 1. 基本の距離報酬
            reward_dist = 10.0 * np.exp(-dist)

            # 2. 保持ボーナス（ここが重要）
            hold_reward = 0.0
            if dist < hold_tolerance:
                consecutive_hold_steps += 1
                max_hold_steps = max(max_hold_steps, consecutive_hold_steps)
                # 長く維持するほど報酬を増やし、保持を主目的に寄せる
                hold_reward = 1.5 + 0.25 * min(consecutive_hold_steps, 40)
                if consecutive_hold_steps > 10:
                    hold_reward += 0.15 * (consecutive_hold_steps - 10)
            else:
                consecutive_hold_steps = 0  # 範囲外に出たらリセット

            # 3. 速度ペナルティ（ピタッと止まるため）
            # ターゲット付近で動いているとマイナス
            stability_penalty = 0.0
            if dist < 0.2:
                proximity = (0.2 - dist) / 0.2
                stability_penalty = -(1.5 + 3.0 * proximity) * abs(curr_vel)

            # 目標近傍で目標から離れる向きの速度を強く抑制
            away_penalty = 0.0
            if dist < 0.3:
                move_away = np.sign(curr_vel) == np.sign(new_angle - current_target)
                if move_away and abs(curr_vel) > 0.01:
                    away_penalty = -2.0 * abs(curr_vel)

            # 4. 方向が逆の筋発火を抑制し、目標近傍では過剰発火を抑える
            antagonist_penalty = 0.0
            if signed_error > 0.02:
                antagonist_penalty = -0.8 * np.sum(learning_spikes[brain.EXTENSORS])
            elif signed_error < -0.02:
                antagonist_penalty = -0.8 * np.sum(learning_spikes[brain.FLEXORS])
            elif dist < hold_tolerance * 1.5:
                antagonist_penalty = -0.25 * np.sum(learning_spikes)

            # 目標を超えたまま加速している場合は追加で減速を促す
            overshoot_penalty = 0.0
            if episode_priority_target and signed_error < -0.04 and curr_vel > 0.02:
                overshoot_penalty = -3.0 * min(0.8, abs(curr_vel))

            # 優先ターゲットでは「目標と逆向きの速度」を強く罰して到達失敗を減らす
            direction_violation_penalty = 0.0
            moving_away = np.sign(curr_vel) == np.sign(new_angle - current_target)
            if episode_priority_target and moving_away and dist > hold_tolerance and abs(curr_vel) > 0.02:
                dist_scale = min(1.0, dist / 0.5)
                direction_violation_penalty = -1.8 * dist_scale * min(1.0, abs(curr_vel))

            # --- 他のコスト計算 ---
            muscle_specific_costs = np.array([0.08, 0.08, 0.08, 0.18, 0.18, 0.25])
            cost_warmup_episodes = max(10, total_episodes // 8)
            cost_scale = min(1.0, ep / float(cost_warmup_episodes))
            spike_cost = np.sum(learning_spikes * muscle_specific_costs) * SPIKE_COST_GAIN * cost_scale

            # 合計報酬の計算
            expected_mode = "hold" if dist < max(0.08, 2.0 * hold_tolerance) else "reach"
            predicted_mode = str(intent.get("snn_mode", intent.get("mode", "reach")))
            intent_match = predicted_mode == expected_mode
            total_steps += 1
            if intent_match:
                intent_match_steps += 1
            intent_reward = 0.25 if intent_match else -0.25
            intent_bias_bonus = intent_bonus_weight if intent_match else -intent_bonus_weight

            if use_v3:
                moving_toward = np.sign(signed_error) == np.sign(curr_vel)
                vel_align = (0.7 if moving_toward else -0.9) * min(1.0, abs(curr_vel))
                time_to_hit_penalty = -0.015 if not hit_registered else 0.0
                overshoot_event_penalty = -1.4 if overshoot_event else 0.0

                if not hit_registered and dist < hold_tolerance:
                    hit_registered = True
                    first_hit_step = t

                if not hit_registered:
                    hit_bonus = 8.0 if first_hit_step == t else 0.0
                    step_reward = sum((
                        6.0 * np.exp(-dist),
                        2.1 * progress_reward,
                        vel_align,
                        time_to_hit_penalty,
                        overshoot_event_penalty,
                        0.5 * intent_reward,
                        0.5 * intent_bias_bonus,
                        -0.7 * spike_cost,
                        hit_bonus,
                    ))
                else:
                    post_hit_steps += 1
                    post_hit_drift_sum += dist
                    if dist < hold_tolerance:
                        consecutive_hold_steps += 1
                    else:
                        consecutive_hold_steps = 0
                    max_hold_steps = max(max_hold_steps, consecutive_hold_steps)

                    ext_level = float(np.sum(learning_spikes[brain.EXTENSORS]))
                    flex_level = float(np.sum(learning_spikes[brain.FLEXORS]))
                    cocontraction = min(ext_level, flex_level) / max(1.0, len(brain.EXTENSORS))
                    cocontract_bonus = 0.45 * min(1.0, cocontraction)
                    hold_stability_reward = 2.4 * np.exp(-8.0 * dist) - 1.4 * abs(curr_vel)
                    drift_penalty = -2.5 * max(0.0, dist - hold_tolerance)

                    step_reward = sum((
                        1.6 * hold_stability_reward,
                        cocontract_bonus,
                        0.4 * vel_align,
                        drift_penalty,
                        0.3 * intent_reward,
                        0.3 * intent_bias_bonus,
                        -SPIKE_COST_HOLD_MULT * spike_cost,
                    ))
                    if consecutive_hold_steps >= required_hold_train_ep:
                        step_reward += 0.2
            else:
                if control_phase == "reach":
                    step_reward = sum((
                        reward_dist,
                        1.2 * progress_reward_gain * progress_reward,
                        0.4 * hold_reward_gain * hold_reward,
                        0.6 * stability_penalty,
                        0.5 * away_penalty,
                        antagonist_penalty,
                        overshoot_penalty,
                        direction_violation_penalty,
                        0.8 * intent_reward,
                        intent_bias_bonus,
                        -spike_cost,
                    ))
                else:
                    step_reward = sum((
                        0.6 * reward_dist,
                        0.5 * progress_reward_gain * progress_reward,
                        1.8 * hold_reward_gain * hold_reward,
                        1.3 * stability_penalty,
                        1.2 * away_penalty,
                        1.2 * antagonist_penalty,
                        1.4 * overshoot_penalty,
                        1.2 * direction_violation_penalty,
                        1.0 * intent_reward,
                        intent_bias_bonus,
                        -SPIKE_COST_HOLD_MULT * spike_cost,
                    ))

            # --- 以下、更新処理 ---
            total_ep_reward += step_reward
            brain.update_weights(curr_angle, curr_vel, learning_spikes, step_reward)
            curr_angle = new_angle
            prev_signed_error = signed_error

        if use_v3:
            terminal_hold_bonus = 0.05 * (max_hold_steps ** 2)
            if terminal_hold_bonus > 0:
                total_ep_reward += terminal_hold_bonus
                brain.update_weights(curr_angle, curr_vel, last_spikes, terminal_hold_bonus)

            if first_hit_step is not None:
                quick_hit_bonus = max(0.0, 4.0 - 0.02 * float(first_hit_step))
                if quick_hit_bonus > 0:
                    total_ep_reward += quick_hit_bonus
                    brain.update_weights(curr_angle, curr_vel, last_spikes, quick_hit_bonus)

            if not hit_registered:
                terminal_miss_penalty = -8.0
            else:
                mean_post_hit_drift = post_hit_drift_sum / float(max(1, post_hit_steps))
                terminal_miss_penalty = -4.0 * max(0.0, mean_post_hit_drift - hold_tolerance)
            if terminal_miss_penalty < 0.0:
                total_ep_reward += terminal_miss_penalty
                brain.update_weights(curr_angle, curr_vel, last_spikes, terminal_miss_penalty)
        else:
            # エピソード終端で「最長保持」に対する追加報酬を与える
            terminal_hold_bonus = 0.12 * (max_hold_steps ** 2)
            if terminal_hold_bonus > 0:
                total_ep_reward += terminal_hold_bonus
                brain.update_weights(curr_angle, curr_vel, last_spikes, terminal_hold_bonus)

            # 優先ターゲットで終端誤差が大きい場合は終端ペナルティを与える
            terminal_dist = abs(current_target - curr_angle)
            terminal_miss_penalty = 0.0
            if episode_priority_target and terminal_dist > (1.5 * hold_tolerance):
                terminal_miss_penalty = -6.0 * terminal_dist
            if terminal_miss_penalty < 0.0:
                total_ep_reward += terminal_miss_penalty
                brain.update_weights(curr_angle, curr_vel, last_spikes, terminal_miss_penalty)

        if use_v3:
            if (not hit_registered) or max_hold_steps < required_hold_train_ep:
                target_failure_counts[target_bucket] += _target_failure_boost(target_bucket, current_target=current_target)
            else:
                target_failure_counts[target_bucket] = max(0.0, target_failure_counts[target_bucket] - 0.25)
        elif max_hold_steps < required_hold_train_ep:
            target_failure_counts[target_bucket] += _target_failure_boost(target_bucket, current_target=current_target)
        else:
            target_failure_counts[target_bucket] = max(0.0, target_failure_counts[target_bucket] - 0.25)

        if save_final_path and ep % 5 == 0:
            brain.save_brain(save_final_path)

        if ep % 10 == 0:
            eval_error = evaluate_brain(sim, brain, bias_gain=eval_bias_gain)
            hold_stats = evaluate_hold_benchmark(
                sim,
                brain,
                tol=hold_tolerance,
                required_hold=required_hold_train_ep,
                zero_input_mode=False,
                bias_gain=eval_bias_gain,
            )
            passive_hold_stats = evaluate_hold_benchmark(
                sim,
                brain,
                tol=hold_tolerance,
                required_hold=required_hold_train_ep,
                zero_input_mode=True,
                bias_gain=0.0,
            )
            reach_hold_stats = evaluate_reach_hold_benchmark_v3(
                sim,
                brain,
                eval_targets=[0.0, 0.3, 1.0, 1.9, 2.1],
                rollout_steps=600,
                tol=max(0.03, hold_tolerance),
                required_hold=required_hold_train_ep,
                bias_gain=eval_bias_gain,
            ) if use_v3 else None
            active_gain_holds = []
            for t in hold_stats["target_holds"]:
                active_h = hold_stats["target_holds"][t]
                passive_h = passive_hold_stats["target_holds"].get(t, 0)
                active_gain_holds.append(max(0.0, float(active_h - passive_h)))
            mean_active_gain_hold = float(np.mean(active_gain_holds)) if active_gain_holds else 0.0
            intent_match_rate = intent_match_steps / float(max(1, total_steps))

            prev_best_eval_error = best_eval_error
            prev_best_hold_success = best_hold_success
            prev_best_active_gain = best_active_gain

            if use_v3 and reach_hold_stats is not None:
                first_hit_success = float(reach_hold_stats["first_hit_success"])
                long_hold_success = float(reach_hold_stats["long_hold_success"])
                post_hit_stability = float(reach_hold_stats["post_hit_stability"])

                if post_hit_stability < best_eval_error:
                    best_eval_error = post_hit_stability
                if long_hold_success > best_hold_success:
                    best_hold_success = long_hold_success
                if first_hit_success > best_active_gain:
                    best_active_gain = first_hit_success

                v3_score = float(
                    2.4 * first_hit_success
                    + 2.8 * long_hold_success
                    - 2.0 * post_hit_stability
                )

                # Avoid saving obviously unstable checkpoints even when scalar score bumps.
                guardrail_ok = all((
                    first_hit_success >= max(0.2, prev_best_active_gain - 0.08),
                    post_hit_stability <= prev_best_eval_error + 0.08,
                ))
                improves_any = v3_score > (best_v3_score + 1e-6)
                is_non_regression = guardrail_ok
                if improves_any and is_non_regression:
                    best_v3_score = v3_score
            else:
                if eval_error < best_eval_error:
                    best_eval_error = eval_error
                if hold_stats["success_rate"] > best_hold_success:
                    best_hold_success = hold_stats["success_rate"]
                if mean_active_gain_hold > best_active_gain:
                    best_active_gain = mean_active_gain_hold

                is_non_regression = all((
                    eval_error <= prev_best_eval_error + 1e-8,
                    hold_stats["success_rate"] >= prev_best_hold_success - 1e-8,
                    mean_active_gain_hold >= prev_best_active_gain - 1e-8,
                ))
                improves_any = any((
                    eval_error < prev_best_eval_error - 1e-8,
                    hold_stats["success_rate"] > prev_best_hold_success + 1e-8,
                    mean_active_gain_hold > prev_best_active_gain + 1e-8,
                ))

            if save_best_path and is_non_regression and improves_any:
                brain.save_brain(save_best_path)
            if use_v3 and reach_hold_stats is not None:
                pbar_ep.set_postfix({
                    "eval": f"{eval_error:.3f}",
                    "fhs": f"{reach_hold_stats['first_hit_success']:.2f}",
                    "lhs": f"{reach_hold_stats['long_hold_success']:.2f}",
                    "phs": f"{reach_hold_stats['post_hit_stability']:.3f}",
                    "best_phs": f"{best_eval_error:.3f}",
                    "best_lhs": f"{best_hold_success:.2f}",
                    "best_fhs": f"{best_active_gain:.2f}",
                    "hold": int(max_hold_steps),
                    "req": int(required_hold_train_ep),
                    "bias": f"{eval_bias_gain:.2f}",
                    "imr": f"{intent_match_rate:.2f}",
                })
            else:
                pbar_ep.set_postfix({
                    "eval_err": f"{eval_error:.3f}",
                    "best": f"{best_eval_error:.3f}",
                    "tol": f"{hold_tolerance:.3f}\n",
                    "hold": int(max_hold_steps),
                    "succ": f"{hold_stats['success_rate']:.2f}",
                    "best_s": f"{best_hold_success:.2f}\n",
                    "pmean": f"{passive_hold_stats['mean_hold']:.2f}",
                    "gain": f"{mean_active_gain_hold:.2f}\n",
                    "best_g": f"{best_active_gain:.2f}",
                    "req": int(required_hold_train_ep),
                    "bias": f"{eval_bias_gain:.2f}",
                    "imr": f"{intent_match_rate:.2f}",
                })


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Elbow train runner")
    parser.add_argument("--episodes", type=int, default=300, help="training episodes")
    parser.add_argument("--model-in", type=str, default="best_brain.json", help="input model path")
    parser.add_argument("--model-out", type=str, default="final_brain.json", help="output model path")
    parser.add_argument("--bias-gain", type=float, default=0.20, help="intent bias gain during training")
    parser.add_argument("--intent-bonus-weight", type=float, default=0.05, help="intent match reward weight")
    parser.add_argument("--brain-version", type=str, choices=["v2", "v3"], default="v3")
    parser.add_argument("--bench-v3", action="store_true", help="run v3 reach-hold benchmark after training")
    parser.add_argument("--seed", type=int, default=None, help="numpy random seed")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)

    sim = MyoElbowController()
    learner_cls_name = "MyoSpikeLearnerV3" if args.brain_version == "v3" else "MyoSpikeLearner"
    learner_cls = getattr(elbow_spike, learner_cls_name, None)
    if learner_cls is None:
        if args.brain_version == "v3":
            from body.arm.elbow.spike import MyoSpikeLearnerV3 as learner_cls
        else:
            from body.arm.elbow.spike import MyoSpikeLearner as learner_cls
    learner = learner_cls(num_muscles=6)

    # 既存のモデルがあればロード
    try:
        learner.load_brain(args.model_in)
        print("[train] 既存モデルをロードしました。")
    except Exception:
        print("[train] 新規モデルで学習を開始します。")

    try:
        train_step(
            sim,
            learner,
            total_episodes=args.episodes,
            bias_gain=args.bias_gain,
            intent_bonus_weight=args.intent_bonus_weight,
        )
    except KeyboardInterrupt:
        print("\n[train] ユーザーによる中断。")
    finally:
        if args.bench_v3:
            stats = evaluate_reach_hold_benchmark_v3(
                sim,
                learner,
                eval_targets=[0.0, 0.3, 1.0, 1.9, 2.1],
                rollout_steps=600,
                tol=0.05,
                required_hold=30,
                bias_gain=args.bias_gain,
            )
            print(
                "[bench-v3] "
                f"first_hit_success={stats['first_hit_success']:.2%} "
                f"first_hit_latency={stats['first_hit_latency']:.1f} "
                f"post_hit_stability={stats['post_hit_stability']:.3f} "
                f"long_hold_success={stats['long_hold_success']:.2%}"
            )
        sim.close()
        learner.save_brain(args.model_out)


if __name__ == "__main__":
    main()
