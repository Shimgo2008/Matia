import os
import sys

if __package__ in (None, ""):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

import argparse
from typing import List

import numpy as np

from body.arm.elbow.muscle import MyoElbowController, snn_control_interface
from body.arm.elbow.spike import MyoSpikeLearner


def _parse_targets(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def run_benchmark(
    controller,
    brain,
    targets,
    tol=0.05,
    required_hold=5,
    rollout_steps=600,
    zero_input_mode=False,
    use_hold_assist=True,
    bias_gain=0.0,
):
    results = []
    success = 0
    dt = controller.dt

    for target in targets:
        controller.env.reset()
        controller.reset_episode_state()
        brain.reset_dynamics(reset_traces=False)
        brain.set_target(float(target))

        curr_angle = controller.env.sim.data.qpos[0]
        curr_vel = 0.0
        run_hold = 0
        best_hold = 0
        hold_mode = False

        for _ in range(rollout_steps):
            if zero_input_mode:
                spikes = np.zeros(brain.num_muscles, dtype=float)
            elif use_hold_assist:
                spikes, hold_mode = controller.hybrid_spikes(
                    brain=brain,
                    target_angle=float(target),
                    current_angle=curr_angle,
                    current_vel=curr_vel,
                    hold_mode=hold_mode,
                    hold_enter=max(0.06, 2.0 * tol),
                    hold_exit=max(0.12, 4.0 * tol),
                    bias_gain=bias_gain,
                )
            else:
                spikes = brain.get_action(curr_angle, curr_vel)
            controller.step(spikes)

            new_angle = float(controller.env.sim.data.qpos[0])
            curr_vel = (new_angle - curr_angle) / dt
            curr_angle = new_angle

            if abs(float(target) - curr_angle) < tol:
                run_hold += 1
                best_hold = max(best_hold, run_hold)
            else:
                run_hold = 0

        ok = best_hold >= required_hold
        if ok:
            success += 1
        results.append((float(target), best_hold, ok, curr_angle))

    mean_hold = sum(item[1] for item in results) / max(1, len(results))
    abs_errors = [abs(target - final_angle) for target, _, _, final_angle in results]
    mean_abs_error = sum(abs_errors) / max(1, len(abs_errors))
    max_abs_error = max(abs_errors) if abs_errors else 0.0
    min_abs_error = min(abs_errors) if abs_errors else 0.0
    success_rate = success / max(1, len(results))
    mode = "passive" if zero_input_mode else "active"
    print("[bench] ------------------------------")
    print(
        f"[bench] mode={mode}, tol={tol:.3f}, required_hold={required_hold}, "
        f"rollout_steps={rollout_steps}, bias_gain={bias_gain:.2f}"
    )
    for target, best_hold, ok, final_angle in results:
        abs_error = abs(target - final_angle)
        print(
            f"[bench] target={target:.2f} final={final_angle:.2f} "
            f"err={abs_error:.2f} best_hold={best_hold} success={ok}"
        )
    print(
        f"[bench] success_rate={success_rate:.2%}, mean_hold={mean_hold:.2f}, "
        f"max_hold={max(item[1] for item in results)}"
    )
    print(
        f"[bench] mean_abs_err={mean_abs_error:.3f}, "
        f"min_abs_err={min_abs_error:.3f}, max_abs_err={max_abs_error:.3f}"
    )
    print("[bench] ------------------------------")

    return {
        "results": results,
        "success_rate": success_rate,
        "mean_hold": mean_hold,
        "mean_abs_error": mean_abs_error,
        "max_abs_error": max_abs_error,
        "min_abs_error": min_abs_error,
    }


def main():
    parser = argparse.ArgumentParser(description="SNN+Spinal制御のテスト")
    parser.add_argument("--arm-bench", action="store_true", help="2DoF arm PoCベンチを実行")
    parser.add_argument("--arm-episodes", type=int, default=6, help="armベンチの評価エピソード数")
    parser.add_argument("--arm-rollout-steps", type=int, default=220, help="armベンチの最大ステップ")
    parser.add_argument("--target", type=float, default=1.0, help="目標角度 (rad)")
    parser.add_argument("--tol", type=float, default=0.05, help="目標保持の許容誤差 (rad)")
    parser.add_argument("--model", type=str, default="best_brain.json", help="使用するモデル")
    parser.add_argument("--bench", action="store_true", help="複数ターゲットのベンチを実行")
    parser.add_argument(
        "--bench-targets",
        type=str,
        default="0.0,0.3,1.0,1.9,2.1",
        help="ベンチ対象角度をカンマ区切りで指定",
    )
    parser.add_argument("--bench-steps", type=int, default=600, help="ベンチの最大ステップ")
    parser.add_argument("--required-hold", type=int, default=5, help="成功判定の連続保持ステップ")
    parser.add_argument("--bench-passive", action="store_true", help="ゼロ入力の受動ベースラインも実行")
    parser.add_argument("--no-hold-assist", action="store_true", help="保持補助関数を使わずSNNのみで評価")
    parser.add_argument("--bias-gain", type=float, default=0.2, help="SNN出力へintentを加える弱バイアス係数")

    args = parser.parse_args()

    if args.arm_bench:
        from body.arm.train import ArmTrainConfig, evaluate_arm_policy

        cfg = ArmTrainConfig(
            env_id="myoArmReachFixed-v0",
            episodes=max(1, int(args.arm_episodes)),
            rollout_steps=max(20, int(args.arm_rollout_steps)),
            save_final_path=None,
            save_best_path=None,
        )
        stats = evaluate_arm_policy(cfg, model_path=args.model, episodes=cfg.episodes, rollout_steps=cfg.rollout_steps)
        print("[arm-bench] ------------------------------")
        for key, value in stats.items():
            print(f"[arm-bench] {key}={float(value):.6f}")
        print("[arm-bench] ------------------------------")
        return

    learner = MyoSpikeLearner()
    myo_sim = MyoElbowController()
    learner.load_brain(args.model)
    learner.reset_dynamics(reset_traces=False)

    if args.bench:
        try:
            targets = _parse_targets(args.bench_targets)
            use_hold_assist = not args.no_hold_assist
            active_stats = run_benchmark(
                myo_sim,
                learner,
                targets=targets,
                tol=args.tol,
                required_hold=args.required_hold,
                rollout_steps=args.bench_steps,
                use_hold_assist=use_hold_assist,
                bias_gain=args.bias_gain,
            )

            if args.bench_passive:
                passive_stats = run_benchmark(
                    myo_sim,
                    learner,
                    targets=targets,
                    tol=args.tol,
                    required_hold=args.required_hold,
                    rollout_steps=args.bench_steps,
                    zero_input_mode=True,
                    use_hold_assist=False,
                )
                passive_holds = {item[0]: item[1] for item in passive_stats["results"]}
                active_gains = []
                print("[bench] ---- active_gain_hold (active - passive) ----")
                for target, active_hold, _, _ in active_stats["results"]:
                    passive_hold = passive_holds.get(target, 0)
                    gain = max(0, active_hold - passive_hold)
                    active_gains.append(gain)
                    print(f"[bench] target={target:.2f} active_gain_hold={gain}")
                mean_gain = float(np.mean(active_gains)) if active_gains else 0.0
                print(f"[bench] mean_active_gain_hold={mean_gain:.2f}")
                print(
                    f"[bench] delta_success={(active_stats['success_rate'] - passive_stats['success_rate']):.2%}, "
                    f"delta_mean_hold={(active_stats['mean_hold'] - passive_stats['mean_hold']):.2f}"
                )
                print(
                    f"[bench] active_mean_abs_err={active_stats['mean_abs_error']:.3f}, "
                    f"passive_mean_abs_err={passive_stats['mean_abs_error']:.3f}"
                )
        finally:
            myo_sim.close()
        return

    snn_control_interface(
        myo_sim,
        learner,
        args.target,
        tol=args.tol,
        save_on_exit=False,
        use_hold_assist=not args.no_hold_assist,
        bias_gain=args.bias_gain,
    )


if __name__ == "__main__":
    main()


# check_limits.py
# from myosuite.utils import gym
# import numpy as np

# env = gym.make('myoElbowPose1D6MRandom-v0')
# env.reset()

# # 1. MuJoCoモデルに定義された理論上の限界値
# jnt_min = env.sim.model.jnt_range[0][0]
# jnt_max = env.sim.model.jnt_range[0][1]

# print(f"--- 物理限界の探索 ---")
# print(f"理論上の可動域 (MuJoCo): {jnt_min:.3f} 〜 {jnt_max:.3f} rad")

# # 2. 実際に動かして「現実的な範囲」を調べる
# # 伸筋をフルパワーにして最小値を探索
# env.reset()
# for _ in range(100):
#     action = np.zeros(6)
#     action[:3] = 1.0 # 伸筋フル
#     env.step(action)
# real_min = env.sim.data.qpos[0]

# # 屈筋をフルパワーにして最大値を探索
# env.reset()
# for _ in range(100):
#     action = np.zeros(6)
#     action[3:] = 1.0 # 屈筋フル
#     env.step(action)
# real_max = env.sim.data.qpos[0]

# print(f"実測の可動域 (Full Power): {real_min:.3f} 〜 {real_max:.3f} rad")
# print(f"----------------------")
# env.close()
