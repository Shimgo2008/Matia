from __future__ import annotations

import argparse
import os
import random
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from myosuite.utils import gym

if __package__ in (None, ""):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from body.arm.channels import ArmActuatorGroups, resolve_actuator_indices
from body.arm.controller import ArmHybridController, BlendConfig
from body.arm.ik import IK3DConfig, SpatialIKAdapter
from body.arm.spike import ArmSpikeLearner, ArmStateVector, ArmTargetVector
from muscle.ik import IKRequest


@dataclass
class ArmTrainConfig:
    env_id: str = "myoArmReachFixed-v0"
    seed: int = 42
    episodes: int = 120
    rollout_steps: int = 320
    # End-effector tolerance in meters for hit/hold checks.
    hold_tol: float = 0.20
    hold_required_early: int = 6
    hold_required_late: int = 18
    save_final_path: str | None = "final_brain.json"
    save_best_path: str | None = "best_brain.json"


class ArmEnvAdapter:
    def __init__(self, env_id: str) -> None:
        self.env = gym.make(env_id)
        self.env.reset()
        self.dt = self._resolve_dt()
        env_any: Any = self.env.unwrapped
        self.model = env_any.sim.model
        self.joint_names = [self.model.id2name(i, "joint") for i in range(self.model.njnt)]
        self.actuator_names = [self.model.id2name(i, "actuator") for i in range(self.model.nu)]

        self.shoulder_pitch_joint_idx = self._joint_index("shoulder_elv", fallback=11)
        self.shoulder_yaw_joint_idx = self._joint_index("shoulder1_r2", fallback=12)
        self.shoulder_roll_joint_idx = self._joint_index("shoulder_rot", fallback=13)
        self.elbow_joint_idx = self._joint_index("elbow_flexion", fallback=14)

        groups = ArmActuatorGroups.default()
        self.actuator_idx = resolve_actuator_indices(self.actuator_names, groups=groups)
        self.shared_indices = tuple(self.actuator_idx.biarticular_shared)
        self.action_dim = int(self.model.nu)

        self.shoulder_pos_names = {"DELT1", "DELT2", "DELT3", "SUPSP", "CORB"}
        self.shoulder_neg_names = {"PECM1", "PECM2", "PECM3", "LAT1", "LAT2", "LAT3", "TMAJ", "INFSP", "SUBSC", "TMIN"}
        self.elbow_pos_names = {"BIClong", "BICshort", "BRA", "BRD", "SUP"}
        self.elbow_neg_names = {"TRIlat", "TRImed", "ANC", "TRIlong"}

        # Axis-specific shoulder mappings (PoC heuristic, muscle couplings are shared).
        self.shoulder_yaw_pos_names = {"DELT3", "INFSP", "TMIN", "LAT1", "LAT2", "LAT3"}
        self.shoulder_yaw_neg_names = {"PECM1", "PECM2", "PECM3", "CORB", "TMAJ"}
        self.shoulder_pitch_pos_names = {"DELT1", "DELT2", "SUPSP", "CORB", "PECM1"}
        self.shoulder_pitch_neg_names = {"LAT1", "LAT2", "LAT3", "TMAJ", "INFSP", "TMIN"}
        self.shoulder_roll_pos_names = {"SUBSC", "PECM2", "PECM3", "TMAJ", "LAT3"}
        self.shoulder_roll_neg_names = {"INFSP", "TMIN", "DELT3"}

        self.shoulder_pos_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_pos_names)
        self.shoulder_neg_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_neg_names)
        self.shoulder_yaw_pos_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_yaw_pos_names)
        self.shoulder_yaw_neg_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_yaw_neg_names)
        self.shoulder_pitch_pos_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_pitch_pos_names)
        self.shoulder_pitch_neg_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_pitch_neg_names)
        self.shoulder_roll_pos_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_roll_pos_names)
        self.shoulder_roll_neg_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.shoulder_roll_neg_names)
        self.elbow_pos_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.elbow_pos_names)
        self.elbow_neg_idx = tuple(i for i, name in enumerate(self.actuator_names) if name in self.elbow_neg_names)

    def _resolve_dt(self) -> float:
        env_any: Any = self.env
        if hasattr(env_any, "dt"):
            return float(getattr(env_any, "dt"))
        model_dt = float(env_any.unwrapped.sim.model.opt.timestep)
        frame_skip = int(getattr(env_any.unwrapped, "frame_skip", 1))
        return model_dt * frame_skip

    def _joint_index(self, name: str, fallback: int) -> int:
        if name in self.joint_names:
            return int(self.joint_names.index(name))
        return int(min(max(0, fallback), len(self.joint_names) - 1))

    def reset(self) -> dict[str, np.ndarray]:
        self.env.reset()
        return self.obs_dict()

    def step(self, action: np.ndarray) -> dict[str, np.ndarray]:
        clipped = np.clip(np.asarray(action, dtype=float), 0.0, 1.0)
        self.env.step(clipped)
        return self.obs_dict()

    def obs_dict(self) -> dict[str, np.ndarray]:
        env_any: Any = self.env.unwrapped
        raw = env_any.get_obs_dict(env_any.sim)
        return {k: np.asarray(v, dtype=float) for k, v in raw.items()}

    def joint_state(self, obs: dict[str, np.ndarray]) -> ArmStateVector:
        qpos = obs["qpos"]
        qvel = obs["qvel"]
        return ArmStateVector(
            shoulder_yaw=float(qpos[self.shoulder_yaw_joint_idx]),
            shoulder_pitch=float(qpos[self.shoulder_pitch_joint_idx]),
            shoulder_roll=float(qpos[self.shoulder_roll_joint_idx]),
            elbow=float(qpos[self.elbow_joint_idx]),
            shoulder_yaw_vel=float(qvel[self.shoulder_yaw_joint_idx]),
            shoulder_pitch_vel=float(qvel[self.shoulder_pitch_joint_idx]),
            shoulder_roll_vel=float(qvel[self.shoulder_roll_joint_idx]),
            elbow_vel=float(qvel[self.elbow_joint_idx]),
        )

    def close(self) -> None:
        self.env.close()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _hold_required(progress: float, cfg: ArmTrainConfig) -> int:
    return cfg.hold_required_early if progress < 0.5 else cfg.hold_required_late


def _hand_target_from_reach_error(
    current_hand: tuple[float, ...],
    obs: dict[str, np.ndarray],
    *,
    reach_gain: float = 1.0,
    target_step_clip: float = 0.25,
) -> tuple[float, float, float]:
    # Build Cartesian IK target directly from current hand position + reach error.
    # This tends to produce smoother diagonal motion than joint-wise heuristics.
    reach_err = np.asarray(obs.get("reach_err", np.zeros(3, dtype=float)), dtype=float)
    hx = float(current_hand[0]) if len(current_hand) > 0 else 0.0
    hy = float(current_hand[1]) if len(current_hand) > 1 else 0.0
    hz = float(current_hand[2]) if len(current_hand) > 2 else 0.0
    delta = np.asarray(reach_gain * reach_err[:3], dtype=float)
    clip = float(max(1e-6, target_step_clip))
    norm = float(np.linalg.norm(delta))
    if norm > clip:
        delta *= clip / norm
    return (
        float(hx + delta[0]),
        float(hy + delta[1]),
        float(hz + delta[2]),
    )


def _ik_command(
    adapter: ArmEnvAdapter,
    state: ArmStateVector,
    q_ref: ArmTargetVector,
    ik_result_reachable: bool,
    *,
    yaw_mix: float,
    pitch_mix: float,
    roll_mix: float,
) -> np.ndarray:
    action = np.zeros(adapter.action_dim, dtype=float)
    kp_sh_yaw, kd_sh_yaw = 0.75, 0.12
    kp_sh_pitch, kd_sh_pitch = 0.95, 0.18
    kp_sh_roll, kd_sh_roll = 0.65, 0.10
    kp_el, kd_el = 1.10, 0.16

    u_yaw = kp_sh_yaw * (q_ref.shoulder_yaw - state.shoulder_yaw) - kd_sh_yaw * state.shoulder_yaw_vel
    u_pitch = kp_sh_pitch * (q_ref.shoulder_pitch - state.shoulder_pitch) - kd_sh_pitch * state.shoulder_pitch_vel
    u_roll = kp_sh_roll * (q_ref.shoulder_roll - state.shoulder_roll) - kd_sh_roll * state.shoulder_roll_vel
    u_el = kp_el * (q_ref.elbow - state.elbow) - kd_el * state.elbow_vel

    def _apply_drive(pos_idx: tuple[int, ...], neg_idx: tuple[int, ...], drive: float, gain: float) -> None:
        mag = float(np.clip(abs(drive) * gain, 0.0, 1.0))
        if drive >= 0.0:
            if pos_idx:
                action[list(pos_idx)] = np.maximum(action[list(pos_idx)], mag)
        else:
            if neg_idx:
                action[list(neg_idx)] = np.maximum(action[list(neg_idx)], mag)

    _apply_drive(adapter.shoulder_yaw_pos_idx, adapter.shoulder_yaw_neg_idx, u_yaw, gain=max(0.0, yaw_mix))
    _apply_drive(adapter.shoulder_pitch_pos_idx, adapter.shoulder_pitch_neg_idx, u_pitch, gain=max(0.0, pitch_mix))
    _apply_drive(adapter.shoulder_roll_pos_idx, adapter.shoulder_roll_neg_idx, u_roll, gain=max(0.0, roll_mix))

    # Fallback aggregate shoulder drive keeps behavior sane if some index groups are missing.
    u_sh = yaw_mix * u_yaw + pitch_mix * u_pitch + roll_mix * u_roll

    sh_mag = float(np.clip(abs(u_sh), 0.0, 1.0))
    el_mag = float(np.clip(abs(u_el), 0.0, 1.0))

    if u_sh >= 0.0:
        action[list(adapter.shoulder_pos_idx)] = sh_mag
    else:
        action[list(adapter.shoulder_neg_idx)] = sh_mag

    if u_el >= 0.0:
        action[list(adapter.elbow_pos_idx)] = el_mag
    else:
        action[list(adapter.elbow_neg_idx)] = el_mag

    if not ik_result_reachable:
        action *= 0.85
    return np.clip(action, 0.0, 1.0)


def _reward(obs: dict[str, np.ndarray], state: ArmStateVector, target: ArmTargetVector, action: np.ndarray) -> float:
    reach_err = float(np.linalg.norm(obs.get("reach_err", np.zeros(3, dtype=float))))
    joint_err = float(
        np.linalg.norm(
            np.array(
                [
                    target.shoulder_yaw - state.shoulder_yaw,
                    target.shoulder_pitch - state.shoulder_pitch,
                    target.shoulder_roll - state.shoulder_roll,
                    target.elbow - state.elbow,
                ],
                dtype=float,
            )
        )
    )
    energy = float(np.mean(np.asarray(action, dtype=float)))
    return float(1.2 - 1.8 * reach_err - 0.7 * joint_err - 0.08 * energy)


def _residual_to_action(residual: np.ndarray) -> np.ndarray:
    # IK-free inference mode: interpret residual around neutral activation 0.5.
    return np.clip(0.5 + np.asarray(residual, dtype=float), 0.0, 1.0)


def _teacher_residual_from_ik(ik_u: np.ndarray) -> np.ndarray:
    # Convert actuator command [0,1] to learner target domain [-1,1].
    return np.clip(2.0 * np.asarray(ik_u, dtype=float) - 1.0, -1.0, 1.0)


def _ik_assist_weight(progress: float, fade_start: float, fade_end: float) -> float:
    p = float(np.clip(progress, 0.0, 1.0))
    s = float(np.clip(fade_start, 0.0, 1.0))
    e = float(np.clip(fade_end, 0.0, 1.0))
    if e <= s:
        return 0.0 if p >= s else 1.0
    if p <= s:
        return 1.0
    if p >= e:
        return 0.0
    return float((e - p) / (e - s))


def evaluate_arm_policy(
    cfg: ArmTrainConfig,
    model_path: str | None,
    episodes: int = 8,
    rollout_steps: int = 280,
    eval_progress: float = 0.66,
    yaw_mix: float = 0.30,
    pitch_mix: float = 0.50,
    roll_mix: float = 0.20,
    reach_gain: float = 0.35,
    target_step_clip: float = 0.12,
    ik_assist: bool = True,
) -> dict[str, float]:
    adapter = ArmEnvAdapter(cfg.env_id)
    ik_cfg = IK3DConfig()
    ik_solver = SpatialIKAdapter(ik_cfg)
    controller = ArmHybridController(BlendConfig())
    learner = ArmSpikeLearner(output_dim=adapter.action_dim, seed=cfg.seed + 1, residual_scale=0.20)
    if model_path and os.path.exists(model_path):
        learner.load_brain(model_path)

    hit_count = 0
    hold_success = 0
    first_hit_latencies: list[float] = []
    joint_track_err: list[float] = []
    energy_proxy: list[float] = []

    try:
        for _ in range(episodes):
            obs = adapter.reset()
            ik_solver.reset()
            learner.reset_dynamics(reset_traces=False)
            run_hold = 0
            first_hit = None

            for step in range(rollout_steps):
                state = adapter.joint_state(obs)
                elbow_ref, hand_now = ik_solver.forward(
                    {
                        "shoulder_yaw": state.shoulder_yaw,
                        "shoulder_pitch": state.shoulder_pitch,
                        "shoulder_roll": state.shoulder_roll,
                        "elbow": state.elbow,
                    }
                )
                hand_target = _hand_target_from_reach_error(
                    hand_now,
                    obs,
                    reach_gain=reach_gain,
                    target_step_clip=target_step_clip,
                )
                ik_result = ik_solver.solve(IKRequest(hand=hand_target, elbow=elbow_ref))
                q_ref = ArmTargetVector(
                    shoulder_yaw=float(ik_result.joint["shoulder_yaw"]),
                    shoulder_pitch=float(ik_result.joint["shoulder_pitch"]),
                    shoulder_roll=float(ik_result.joint["shoulder_roll"]),
                    elbow=float(ik_result.joint["elbow"]),
                )

                ik_u = _ik_command(
                    adapter,
                    state,
                    q_ref,
                    ik_result.reachable,
                    yaw_mix=yaw_mix,
                    pitch_mix=pitch_mix,
                    roll_mix=roll_mix,
                )
                residual = learner.get_action(state, q_ref)
                if ik_assist:
                    blended = controller.blend_commands(
                        ik_u,
                        residual,
                        progress=float(np.clip(eval_progress, 0.0, 1.0)),
                        shared_indices=adapter.shared_indices,
                    )
                else:
                    blended = _residual_to_action(residual)

                obs = adapter.step(blended)
                ee_err = float(np.linalg.norm(obs.get("reach_err", np.zeros(3, dtype=float))))
                qerr = float(
                    np.linalg.norm(
                        np.array(
                            [
                                q_ref.shoulder_yaw - state.shoulder_yaw,
                                q_ref.shoulder_pitch - state.shoulder_pitch,
                                q_ref.shoulder_roll - state.shoulder_roll,
                                q_ref.elbow - state.elbow,
                            ],
                            dtype=float,
                        )
                    )
                )
                joint_track_err.append(qerr)
                energy_proxy.append(float(np.mean(blended)))

                if ee_err < cfg.hold_tol:
                    run_hold += 1
                    if first_hit is None:
                        first_hit = step + 1
                else:
                    run_hold = 0

            if first_hit is not None:
                hit_count += 1
                first_hit_latencies.append(float(first_hit))
            if run_hold >= cfg.hold_required_late:
                hold_success += 1

        ee_success_rate = hit_count / max(1, episodes)
        ee_hold_success = hold_success / max(1, episodes)
        return {
            "ee_success_rate": float(ee_success_rate),
            "ee_hold_success": float(ee_hold_success),
            "ee_first_hit_latency": float(np.mean(first_hit_latencies) if first_hit_latencies else rollout_steps),
            "joint_tracking_error": float(np.mean(joint_track_err) if joint_track_err else 0.0),
            "energy_proxy": float(np.mean(energy_proxy) if energy_proxy else 0.0),
        }
    finally:
        adapter.close()


def evaluate_arm_policy_multi_seed(
    cfg: ArmTrainConfig,
    model_path: str,
    *,
    seed_count: int = 3,
    episodes: int = 8,
    rollout_steps: int = 280,
    eval_progress: float = 0.66,
    reach_gate: float = 0.60,
    hold_gate: float = 0.40,
    yaw_mix: float = 0.30,
    pitch_mix: float = 0.50,
    roll_mix: float = 0.20,
    reach_gain: float = 0.35,
    target_step_clip: float = 0.12,
    ik_assist: bool = True,
) -> dict[str, float]:
    keys = [
        "ee_success_rate",
        "ee_hold_success",
        "ee_first_hit_latency",
        "joint_tracking_error",
        "energy_proxy",
    ]
    values: dict[str, list[float]] = {k: [] for k in keys}

    for i in range(max(1, seed_count)):
        eval_cfg = ArmTrainConfig(
            env_id=cfg.env_id,
            seed=cfg.seed + i,
            episodes=cfg.episodes,
            rollout_steps=cfg.rollout_steps,
            hold_tol=cfg.hold_tol,
            hold_required_early=cfg.hold_required_early,
            hold_required_late=cfg.hold_required_late,
            save_final_path=None,
            save_best_path=None,
        )
        metrics = evaluate_arm_policy(
            eval_cfg,
            model_path=model_path,
            episodes=episodes,
            rollout_steps=rollout_steps,
            eval_progress=eval_progress,
            yaw_mix=yaw_mix,
            pitch_mix=pitch_mix,
            roll_mix=roll_mix,
            reach_gain=reach_gain,
            target_step_clip=target_step_clip,
            ik_assist=ik_assist,
        )
        for k in keys:
            values[k].append(float(metrics[k]))

    out: dict[str, float] = {}
    for k in keys:
        arr = np.asarray(values[k], dtype=float)
        out[f"{k}_mean"] = float(np.mean(arr))
        out[f"{k}_std"] = float(np.std(arr))

    out["seed_count"] = float(max(1, seed_count))
    out["reach_gate"] = float(reach_gate)
    out["hold_gate"] = float(hold_gate)
    out["gate_pass_reach"] = 1.0 if out["ee_success_rate_mean"] >= float(reach_gate) else 0.0
    out["gate_pass_hold"] = 1.0 if out["ee_hold_success_mean"] >= float(hold_gate) else 0.0
    out["gate_pass_all"] = 1.0 if (out["gate_pass_reach"] > 0.5 and out["gate_pass_hold"] > 0.5) else 0.0
    return out


def collect_arm_rollout_trace(
    cfg: ArmTrainConfig,
    model_path: str,
    *,
    rollout_steps: int = 280,
    eval_progress: float = 0.66,
    yaw_mix: float = 0.30,
    pitch_mix: float = 0.50,
    roll_mix: float = 0.20,
    reach_gain: float = 0.35,
    target_step_clip: float = 0.12,
    ik_assist: bool = True,
) -> dict[str, Any]:
    adapter = ArmEnvAdapter(cfg.env_id)
    ik_cfg = IK3DConfig()
    ik_solver = SpatialIKAdapter(ik_cfg)
    controller = ArmHybridController(BlendConfig())
    learner = ArmSpikeLearner(output_dim=adapter.action_dim, seed=cfg.seed + 1, residual_scale=0.20)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    learner.load_brain(model_path)

    trace: dict[str, Any] = {
        "meta": {
            "env_id": cfg.env_id,
            "seed": int(cfg.seed),
            "hold_tol": float(cfg.hold_tol),
            "rollout_steps": int(rollout_steps),
            "eval_progress": float(np.clip(eval_progress, 0.0, 1.0)),
            "dt": float(adapter.dt),
        },
        "series": {
            "step": [],
            "shoulder_yaw": [],
            "shoulder": [],
            "shoulder_roll": [],
            "elbow": [],
            "shoulder_yaw_ref": [],
            "shoulder_ref": [],
            "shoulder_roll_ref": [],
            "elbow_ref": [],
            "ee_error": [],
            "joint_error": [],
            "energy": [],
        },
    }

    try:
        obs = adapter.reset()
        ik_solver.reset()
        learner.reset_dynamics(reset_traces=False)

        for step in range(int(max(1, rollout_steps))):
            state = adapter.joint_state(obs)
            elbow_ref, hand_now = ik_solver.forward(
                {
                    "shoulder_yaw": state.shoulder_yaw,
                    "shoulder_pitch": state.shoulder_pitch,
                    "shoulder_roll": state.shoulder_roll,
                    "elbow": state.elbow,
                }
            )
            hand_target = _hand_target_from_reach_error(
                hand_now,
                obs,
                reach_gain=reach_gain,
                target_step_clip=target_step_clip,
            )
            ik_result = ik_solver.solve(IKRequest(hand=hand_target, elbow=elbow_ref))
            q_ref = ArmTargetVector(
                shoulder_yaw=float(ik_result.joint["shoulder_yaw"]),
                shoulder_pitch=float(ik_result.joint["shoulder_pitch"]),
                shoulder_roll=float(ik_result.joint["shoulder_roll"]),
                elbow=float(ik_result.joint["elbow"]),
            )

            ik_u = _ik_command(
                adapter,
                state,
                q_ref,
                ik_result.reachable,
                yaw_mix=yaw_mix,
                pitch_mix=pitch_mix,
                roll_mix=roll_mix,
            )
            residual = learner.get_action(state, q_ref)
            if ik_assist:
                blended = controller.blend_commands(
                    ik_u,
                    residual,
                    progress=float(np.clip(eval_progress, 0.0, 1.0)),
                    shared_indices=adapter.shared_indices,
                )
            else:
                blended = _residual_to_action(residual)

            obs = adapter.step(blended)
            ee_err = float(np.linalg.norm(obs.get("reach_err", np.zeros(3, dtype=float))))
            qerr = float(
                np.linalg.norm(
                    np.array(
                        [
                            q_ref.shoulder_yaw - state.shoulder_yaw,
                            q_ref.shoulder_pitch - state.shoulder_pitch,
                            q_ref.shoulder_roll - state.shoulder_roll,
                            q_ref.elbow - state.elbow,
                        ],
                        dtype=float,
                    )
                )
            )

            trace["series"]["step"].append(int(step + 1))
            trace["series"]["shoulder_yaw"].append(float(state.shoulder_yaw))
            trace["series"]["shoulder"].append(float(state.shoulder_pitch))
            trace["series"]["shoulder_roll"].append(float(state.shoulder_roll))
            trace["series"]["elbow"].append(float(state.elbow))
            trace["series"]["shoulder_yaw_ref"].append(float(q_ref.shoulder_yaw))
            trace["series"]["shoulder_ref"].append(float(q_ref.shoulder_pitch))
            trace["series"]["shoulder_roll_ref"].append(float(q_ref.shoulder_roll))
            trace["series"]["elbow_ref"].append(float(q_ref.elbow))
            trace["series"]["ee_error"].append(float(ee_err))
            trace["series"]["joint_error"].append(float(qerr))
            trace["series"]["energy"].append(float(np.mean(blended)))

        return trace
    finally:
        adapter.close()


def train_step(
    cfg: ArmTrainConfig,
    *,
    bias_gain: float = 0.15,
    lambda_early: float = 0.2,
    lambda_mid: float = 0.5,
    lambda_late: float = 0.8,
    hand_weight: float = 1.0,
    elbow_weight: float = 0.25,
    intent_bonus: float = 0.08,
    residual_scale: float = 0.25,
    eval_progress: float = 0.66,
    yaw_mix: float = 0.30,
    pitch_mix: float = 0.50,
    roll_mix: float = 0.20,
    reach_gain: float = 0.35,
    target_step_clip: float = 0.12,
    model_in: str | None = None,
    cold_start: bool = False,
    teacher_supervised: bool = True,
    teacher_until_progress: float = 0.60,
    teacher_lr: float = 0.008,
    eval_ik_assist: bool = True,
    ik_fade_start: float = 0.20,
    ik_fade_end: float = 0.90,
) -> dict[str, float]:
    _set_seed(cfg.seed)

    adapter = ArmEnvAdapter(cfg.env_id)
    ik_cfg = IK3DConfig(hand_weight=hand_weight, elbow_weight=elbow_weight)
    ik_solver = SpatialIKAdapter(ik_cfg)
    controller = ArmHybridController(
        BlendConfig(
            lambda_early=lambda_early,
            lambda_mid=lambda_mid,
            lambda_late=lambda_late,
            shared_gain=max(0.4, 1.0 - 0.6 * float(bias_gain)),
        )
    )
    learner = ArmSpikeLearner(
        output_dim=adapter.action_dim,
        seed=cfg.seed,
        residual_scale=residual_scale,
        zero_init=bool(cold_start),
    )
    if model_in and os.path.exists(model_in):
        learner.load_brain(model_in)

    best_score = -1e9
    best_metrics: dict[str, float] = {}

    try:
        for ep in range(cfg.episodes):
            progress = ep / float(max(1, cfg.episodes - 1))
            required_hold = _hold_required(progress, cfg)
            obs = adapter.reset()
            ik_solver.reset()
            learner.reset_dynamics(reset_traces=False)

            run_hold = 0
            first_hit = None
            ep_rewards: list[float] = []
            ep_joint_err: list[float] = []
            ep_energy: list[float] = []

            for step in range(cfg.rollout_steps):
                state = adapter.joint_state(obs)
                elbow_ref, hand_now = ik_solver.forward(
                    {
                        "shoulder_yaw": state.shoulder_yaw,
                        "shoulder_pitch": state.shoulder_pitch,
                        "shoulder_roll": state.shoulder_roll,
                        "elbow": state.elbow,
                    }
                )
                hand_target = _hand_target_from_reach_error(
                    hand_now,
                    obs,
                    reach_gain=reach_gain,
                    target_step_clip=target_step_clip,
                )
                ik_result = ik_solver.solve(IKRequest(hand=hand_target, elbow=elbow_ref, apply_rate_limit=True))
                q_ref = ArmTargetVector(
                    shoulder_yaw=float(ik_result.joint["shoulder_yaw"]),
                    shoulder_pitch=float(ik_result.joint["shoulder_pitch"]),
                    shoulder_roll=float(ik_result.joint["shoulder_roll"]),
                    elbow=float(ik_result.joint["elbow"]),
                )

                ik_u = _ik_command(
                    adapter,
                    state,
                    q_ref,
                    ik_result.reachable,
                    yaw_mix=yaw_mix,
                    pitch_mix=pitch_mix,
                    roll_mix=roll_mix,
                )
                residual = learner.get_action(state, q_ref)
                blended_ik = controller.blend_commands(
                    ik_u,
                    residual,
                    progress=progress,
                    shared_indices=adapter.shared_indices,
                )
                residual_only = _residual_to_action(residual)
                assist_w = _ik_assist_weight(progress, ik_fade_start, ik_fade_end)
                blended = np.clip(assist_w * blended_ik + (1.0 - assist_w) * residual_only, 0.0, 1.0)
                blended = np.clip((1.0 - bias_gain) * blended + (assist_w * bias_gain) * ik_u, 0.0, 1.0)

                next_obs = adapter.step(blended)
                reward = _reward(next_obs, state, q_ref, blended)

                intent = learner.get_intent(state, q_ref)
                if str(intent.get("mode", "reach")) == "hold":
                    reward += float(intent_bonus)

                if teacher_supervised:
                    teacher_cut = float(np.clip(teacher_until_progress, 0.0, 1.0))
                    if progress <= teacher_cut:
                        teacher_target = _teacher_residual_from_ik(ik_u)
                        learner.supervised_update(
                            state,
                            q_ref,
                            teacher_target,
                            lr=float(max(1e-5, teacher_lr)),
                        )

                learner.update_weights(state, q_ref, residual, reward_signal=reward)

                ee_err = float(np.linalg.norm(next_obs.get("reach_err", np.zeros(3, dtype=float))))
                qerr = float(
                    np.linalg.norm(
                        np.array(
                            [
                                q_ref.shoulder_yaw - state.shoulder_yaw,
                                q_ref.shoulder_pitch - state.shoulder_pitch,
                                q_ref.shoulder_roll - state.shoulder_roll,
                                q_ref.elbow - state.elbow,
                            ],
                            dtype=float,
                        )
                    )
                )

                if ee_err < cfg.hold_tol:
                    run_hold += 1
                    if first_hit is None:
                        first_hit = step + 1
                else:
                    run_hold = 0

                ep_rewards.append(reward)
                ep_joint_err.append(qerr)
                ep_energy.append(float(np.mean(blended)))
                obs = next_obs

            success = 1.0 if first_hit is not None else 0.0
            hold_ok = 1.0 if run_hold >= required_hold else 0.0
            score = (
                2.4 * success
                + 1.6 * hold_ok
                + 0.25 * float(np.mean(ep_rewards) if ep_rewards else 0.0)
                - 0.7 * float(np.mean(ep_joint_err) if ep_joint_err else 0.0)
                - 0.05 * float(np.mean(ep_energy) if ep_energy else 0.0)
            )

            if score > best_score:
                best_score = score
                if cfg.save_best_path:
                    learner.save_brain(cfg.save_best_path)

            if (ep + 1) % max(1, cfg.episodes // 8) == 0:
                print(
                    f"[arm-train] ep={ep+1}/{cfg.episodes} score={score:.3f} "
                    f"success={success:.2f} hold={hold_ok:.2f} "
                    f"mean_reward={float(np.mean(ep_rewards) if ep_rewards else 0.0):.3f}"
                )

        if cfg.save_final_path:
            learner.save_brain(cfg.save_final_path)

        eval_metrics = evaluate_arm_policy(
            cfg,
            model_path=cfg.save_best_path or cfg.save_final_path,
            eval_progress=float(np.clip(eval_progress, 0.0, 1.0)),
            yaw_mix=yaw_mix,
            pitch_mix=pitch_mix,
            roll_mix=roll_mix,
            reach_gain=reach_gain,
            target_step_clip=target_step_clip,
            ik_assist=bool(eval_ik_assist),
        )
        best_metrics = {
            "score": float(best_score),
            **eval_metrics,
        }
        return best_metrics
    finally:
        adapter.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Arm 2DoF IK+SNN PoC")
    parser.add_argument("--env-id", type=str, default="myoArmReachFixed-v0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--rollout-steps", type=int, default=320)
    parser.add_argument("--hold-tol", type=float, default=0.20)
    parser.add_argument("--bias-gain", type=float, default=0.15)
    parser.add_argument("--intent-bonus", type=float, default=0.08)
    parser.add_argument("--residual-scale", type=float, default=0.25)
    parser.add_argument("--yaw-mix", type=float, default=0.30, help="IK shoulder yaw contribution scale")
    parser.add_argument("--pitch-mix", type=float, default=0.50, help="IK shoulder pitch contribution scale")
    parser.add_argument("--roll-mix", type=float, default=0.20, help="IK shoulder roll contribution scale")
    parser.add_argument("--reach-gain", type=float, default=0.35, help="Scale from reach_err to Cartesian IK target delta")
    parser.add_argument("--target-step-clip", type=float, default=0.12, help="Max Cartesian target delta per step [m]")
    parser.add_argument("--train-eval-progress", type=float, default=0.66, help="Blend progress used for post-train evaluation [0,1]")
    parser.add_argument("--lambda-early", type=float, default=0.2)
    parser.add_argument("--lambda-mid", type=float, default=0.5)
    parser.add_argument("--lambda-late", type=float, default=0.8)
    parser.add_argument("--hand-weight", type=float, default=1.0)
    parser.add_argument("--elbow-weight", type=float, default=0.25)
    parser.add_argument("--model-in", type=str, default=None)
    parser.add_argument("--cold-start", action="store_true", help="Initialize residual learner with zero weights (default: hot start)")
    parser.add_argument("--teacher-supervised", action="store_true", help="Use IK-guided supervised updates during early training")
    parser.add_argument("--teacher-until-progress", type=float, default=0.60, help="Progress threshold for IK teacher supervision [0,1]")
    parser.add_argument("--teacher-lr", type=float, default=0.008, help="Learning rate for IK supervised update")
    parser.add_argument("--ik-fade-start", type=float, default=0.20, help="Training progress where IK fade-out starts [0,1]")
    parser.add_argument("--ik-fade-end", type=float, default=0.90, help="Training progress where IK assist reaches zero [0,1]")
    parser.add_argument("--save-final", type=str, default="final_brain.json")
    parser.add_argument("--save-best", type=str, default="best_brain.json")
    parser.add_argument("--eval-only", action="store_true", help="Run only multi-seed evaluation without training")
    parser.add_argument("--eval-model", type=str, default=None, help="Model file path used in --eval-only")
    parser.add_argument("--eval-seeds", type=int, default=3, help="Number of seeds for multi-seed evaluation")
    parser.add_argument("--eval-episodes", type=int, default=8, help="Episodes per seed in --eval-only")
    parser.add_argument("--eval-rollout-steps", type=int, default=280, help="Rollout steps per episode in --eval-only")
    parser.add_argument("--eval-progress", type=float, default=0.66, help="Blend progress used in evaluation [0,1]")
    parser.add_argument("--trace-out", type=str, default=None, help="Optional JSON path for one rollout trace in --eval-only mode")
    parser.add_argument("--reach-gate", type=float, default=0.60, help="Pass threshold for ee_success_rate_mean")
    parser.add_argument("--hold-gate", type=float, default=0.40, help="Pass threshold for ee_hold_success_mean")
    parser.add_argument("--residual-only-eval", action="store_true", help="Disable IK assist during eval/trace and run residual-only inference")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = ArmTrainConfig(
        env_id=args.env_id,
        seed=args.seed,
        episodes=args.episodes,
        rollout_steps=args.rollout_steps,
        hold_tol=args.hold_tol,
        save_final_path=args.save_final,
        save_best_path=args.save_best,
    )

    if args.eval_only:
        model_path = args.eval_model or args.save_best or args.save_final
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(
                "Evaluation model not found. Use --eval-model <path> or provide an existing --save-best/--save-final file."
            )
        summary = evaluate_arm_policy_multi_seed(
            cfg,
            model_path=model_path,
            seed_count=max(1, int(args.eval_seeds)),
            episodes=max(1, int(args.eval_episodes)),
            rollout_steps=max(20, int(args.eval_rollout_steps)),
            eval_progress=float(np.clip(args.eval_progress, 0.0, 1.0)),
            reach_gate=float(args.reach_gate),
            hold_gate=float(args.hold_gate),
            yaw_mix=float(max(0.0, args.yaw_mix)),
            pitch_mix=float(max(0.0, args.pitch_mix)),
            roll_mix=float(max(0.0, args.roll_mix)),
            reach_gain=float(max(0.01, args.reach_gain)),
            target_step_clip=float(max(0.01, args.target_step_clip)),
            ik_assist=not bool(args.residual_only_eval),
        )
        print("[arm-eval] done")
        for k, v in summary.items():
            print(f"[arm-eval] {k}={v:.6f}")
        if args.trace_out:
            import json

            trace = collect_arm_rollout_trace(
                cfg,
                model_path=model_path,
                rollout_steps=max(20, int(args.eval_rollout_steps)),
                eval_progress=float(np.clip(args.eval_progress, 0.0, 1.0)),
                yaw_mix=float(max(0.0, args.yaw_mix)),
                pitch_mix=float(max(0.0, args.pitch_mix)),
                roll_mix=float(max(0.0, args.roll_mix)),
                reach_gain=float(max(0.01, args.reach_gain)),
                target_step_clip=float(max(0.01, args.target_step_clip)),
                ik_assist=not bool(args.residual_only_eval),
            )
            out_dir = os.path.dirname(args.trace_out)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.trace_out, "w", encoding="utf-8") as f:
                json.dump(trace, f, ensure_ascii=True, indent=2)
            print(f"[arm-eval] trace_saved={args.trace_out}")
        return

    metrics = train_step(
        cfg,
        bias_gain=args.bias_gain,
        lambda_early=args.lambda_early,
        lambda_mid=args.lambda_mid,
        lambda_late=args.lambda_late,
        hand_weight=args.hand_weight,
        elbow_weight=args.elbow_weight,
        intent_bonus=args.intent_bonus,
        residual_scale=float(np.clip(args.residual_scale, 0.01, 1.0)),
        eval_progress=float(np.clip(args.train_eval_progress, 0.0, 1.0)),
        yaw_mix=float(max(0.0, args.yaw_mix)),
        pitch_mix=float(max(0.0, args.pitch_mix)),
        roll_mix=float(max(0.0, args.roll_mix)),
        reach_gain=float(max(0.01, args.reach_gain)),
        target_step_clip=float(max(0.01, args.target_step_clip)),
        model_in=args.model_in,
        cold_start=bool(args.cold_start),
        teacher_supervised=bool(args.teacher_supervised),
        teacher_until_progress=float(np.clip(args.teacher_until_progress, 0.0, 1.0)),
        teacher_lr=float(max(1e-5, args.teacher_lr)),
        ik_fade_start=float(np.clip(args.ik_fade_start, 0.0, 1.0)),
        ik_fade_end=float(np.clip(args.ik_fade_end, 0.0, 1.0)),
        eval_ik_assist=not bool(args.residual_only_eval),
    )

    print("[arm-train] done")
    for k, v in metrics.items():
        print(f"[arm-train] {k}={v:.6f}")


if __name__ == "__main__":
    main()
