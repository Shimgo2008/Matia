from __future__ import annotations

import json
from typing import cast

import numpy as np
from myosuite.utils import gym

from muscle.main import AbstractMyoController, EnvProtocol, SNNBrainProtocol, snn_control_interface


class SuperMuscle:
    def __init__(self, num_muscles: int = 6):
        self.activations = np.zeros(num_muscles)
        self.muscle_gains = np.array([0.8, 0.9, 0.7, 0.8, 0.8, 1.2])
        self.tau_up = 0.04
        self.tau_down = 0.06

    def update(self, spikes, dt: float = 0.05) -> np.ndarray:
        for i in range(len(self.activations)):
            target = 1.0 if spikes[i] > 0 else 0.0
            tau = self.tau_up if target > self.activations[i] else self.tau_down
            if target > self.activations[i]:
                self.activations[i] = 1 - np.exp(-dt / tau) * (1 - self.activations[i])
            else:
                self.activations[i] = np.exp(-dt / tau) * self.activations[i]
        return np.clip(self.activations * self.muscle_gains, 0.0, 1.0)

    def reset(self) -> None:
        self.activations.fill(0.0)


class MyoElbowController(AbstractMyoController):
    """肘1自由度の具体コントローラ実装。"""

    def __init__(self, env_name: str = "myoElbowPose1D6MRandom-v0"):
        self.env = gym.make(env_name)
        self.env.reset()
        self.dt = self._resolve_dt()
        self.spinal_cord = SuperMuscle(num_muscles=6)
        self.history: list[dict[str, float | list[float]]] = []

    def _resolve_dt(self) -> float:
        env = self.env
        if hasattr(env, "dt"):
            return float(getattr(env, "dt"))
        if hasattr(env, "sim") and hasattr(getattr(env, "sim"), "model"):
            sim = getattr(env, "sim")
            model_dt = float(sim.model.opt.timestep)
            frame_skip = int(getattr(env, "frame_skip", 1))
            return model_dt * frame_skip
        return 0.02

    def reset_episode_state(self, clear_history: bool = False) -> None:
        self.spinal_cord.reset()
        if clear_history:
            self.history = []

    def hold_assist_spikes(self, target_angle: float, current_angle: float, current_vel: float) -> np.ndarray:
        extensors = [0, 1, 2]
        flexors = [3, 4, 5]

        spikes = np.zeros(6, dtype=float)
        error = float(target_angle - current_angle)
        u = 3.2 * error - 1.4 * float(current_vel)
        deadband = 0.05

        if abs(error) < deadband and abs(current_vel) < 0.05:
            return spikes

        drive = min(1.5, abs(u))
        if u > deadband:
            if drive > 0.10:
                spikes[flexors] = 1.0
            if drive > 0.65:
                spikes[5] = 1.0
        elif u < -deadband:
            if drive > 0.10:
                spikes[extensors] = 1.0
            if drive > 0.65:
                spikes[1] = 1.0

        return spikes

    def reach_assist_spikes(
        self,
        target_angle: float,
        current_angle: float,
        current_vel: float,
        effort: float = 0.7,
        damping: float = 0.6,
    ) -> np.ndarray:
        extensors = [0, 1, 2]
        flexors = [3, 4, 5]

        spikes = np.zeros(6, dtype=float)
        error = float(target_angle - current_angle)
        vel = float(current_vel)
        kd = 0.4 + 1.2 * float(np.clip(damping, 0.0, 1.0))
        u = 2.8 * error - kd * vel
        drive = abs(u) * float(np.clip(effort, 0.0, 1.0))

        if u > 0.02:
            if drive > 0.08:
                spikes[flexors] = 1.0
            if drive > 0.55:
                spikes[5] = 1.0
        elif u < -0.02:
            if drive > 0.08:
                spikes[extensors] = 1.0
            if drive > 0.55:
                spikes[1] = 1.0

        return spikes

    def execute_intent(
        self,
        intent: dict[str, object],
        target_angle: float,
        current_angle: float,
        current_vel: float,
    ) -> np.ndarray:
        mode = str(intent.get("mode", "reach"))
        effort = float(intent.get("effort", 0.7))
        damping = float(intent.get("damping", 0.6))

        if mode == "hold":
            return self.hold_assist_spikes(target_angle, current_angle, current_vel)
        return self.reach_assist_spikes(target_angle, current_angle, current_vel, effort=effort, damping=damping)

    def command_spikes(
        self,
        brain: SNNBrainProtocol,
        target_angle: float,
        current_angle: float,
        current_vel: float,
        hold_mode: bool,
        hold_enter: float = 0.08,
        hold_exit: float = 0.16,
        bias_gain: float = 0.0,
    ) -> tuple[np.ndarray, bool, dict[str, object], np.ndarray]:
        intent = dict(brain.get_intent(current_angle, current_vel))
        intent["snn_mode"] = intent.get("mode", "reach")
        snn_spikes = np.array(intent.get("snn_spikes", [0.0] * 6), dtype=float)
        snn_spikes = np.clip(snn_spikes, 0.0, 1.0)
        error = abs(float(target_angle - current_angle))

        abs_target = abs(float(target_angle))
        if abs_target >= 1.6:
            enter_gain = 1.25
            exit_gain = 1.20
            enter_vel_limit = 0.45
            exit_vel_limit = 0.80
        elif abs_target >= 0.9:
            enter_gain = 1.15
            exit_gain = 1.10
            enter_vel_limit = 0.40
            exit_vel_limit = 0.75
        else:
            enter_gain = 1.00
            exit_gain = 1.00
            enter_vel_limit = 0.35
            exit_vel_limit = 0.70

        tuned_enter = hold_enter * enter_gain
        tuned_exit = hold_exit * exit_gain

        if hold_mode:
            if error > tuned_exit or abs(float(current_vel)) > exit_vel_limit:
                hold_mode = False
        else:
            if error < tuned_enter and abs(float(current_vel)) < enter_vel_limit:
                hold_mode = True

        if hold_mode:
            intent["mode"] = "hold"
        intent_spikes = self.execute_intent(intent, target_angle, current_angle, current_vel)
        g = float(np.clip(bias_gain, 0.0, 1.0))
        if hold_mode:
            g = max(g, 0.20)
        final_spikes = np.clip((1.0 - g) * snn_spikes + g * intent_spikes, 0.0, 1.0)
        return final_spikes, hold_mode, intent, snn_spikes

    def hybrid_spikes(
        self,
        brain: SNNBrainProtocol,
        target_angle: float,
        current_angle: float,
        current_vel: float,
        hold_mode: bool,
        hold_enter: float = 0.08,
        hold_exit: float = 0.16,
        bias_gain: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        spikes, hold_mode, _, _ = self.command_spikes(
            brain=brain,
            target_angle=target_angle,
            current_angle=current_angle,
            current_vel=current_vel,
            hold_mode=hold_mode,
            hold_enter=hold_enter,
            hold_exit=hold_exit,
            bias_gain=bias_gain,
        )
        return spikes, hold_mode

    def step(self, spikes: np.ndarray) -> object:
        activations = self.spinal_cord.update(spikes, dt=self.dt)
        obs, _, _, _, _ = self.env.step(activations)

        env = cast(EnvProtocol, self.env)
        self.history.append(
            {
                "angle": float(env.sim.data.qpos[0]),
                "muscles": env.sim.data.act.tolist(),
                "spikes": spikes.tolist(),
            }
        )
        return obs

    def save(self, filename: str = "data.json") -> None:
        with open(filename, "w") as f:
            json.dump(self.history, f)
        print(f"Saved {len(self.history)} frames.")

    def close(self) -> None:
        self.env.close()


__all__ = ["SuperMuscle", "MyoElbowController", "snn_control_interface"]
