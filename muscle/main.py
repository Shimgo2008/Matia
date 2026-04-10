from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Protocol

import numpy as np


class SimDataProtocol(Protocol):
    qpos: np.ndarray


class SimProtocol(Protocol):
    data: SimDataProtocol


class EnvProtocol(Protocol):
    sim: SimProtocol

    def rest(self) -> object:
        ...


class SNNBrainProtocol(Protocol):
    target_angle: float

    def set_target(self, angle: float) -> None:
        ...

    def get_action(self, current_angle: float, velocity: float) -> np.ndarray:
        ...

    def get_intent(self, current_angle: float, velocity: float) -> Mapping[str, object]:
        ...


class AbstractMyoController(ABC):
    """部位別コントローラの抽象インターフェース。"""

    env: EnvProtocol
    dt: float

    @abstractmethod
    def reset_episode_state(self, clear_history: bool = False) -> None:
        pass

    @abstractmethod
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
        pass

    @abstractmethod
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
        pass

    @abstractmethod
    def step(self, spikes: np.ndarray) -> object:
        pass

    @abstractmethod
    def save(self, filename: str = "data.json") -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass


# --- インターフェース部分 ---

def snn_control_interface(
    controller: AbstractMyoController,
    brain: SNNBrainProtocol,
    target_angle: float,
    tol: float = 0.05,
    save_on_exit: bool = False,
    use_hold_assist: bool = True,
    bias_gain: float = 0.0,
) -> None:
    print(f"SNN+Spinal制御開始... Target: {target_angle} rad")
    controller.reset_episode_state(clear_history=True)
    brain.set_target(target_angle)
    step = 0
    hold_steps = 0
    REQUIRED_HOLD = 40
    dt = controller.dt
    env = controller.env
    prev_angle = env.sim.data.qpos[0]
    hold_mode = False

    try:
        while True:
            step += 1
            current_angle = env.sim.data.qpos[0]
            curr_vel = (current_angle - prev_angle) / dt

            intent = {"mode": "direct"}
            if use_hold_assist:
                spikes, hold_mode, intent, _ = controller.command_spikes(
                    brain=brain,
                    target_angle=target_angle,
                    current_angle=current_angle,
                    current_vel=curr_vel,
                    hold_mode=hold_mode,
                    hold_enter=max(0.06, 2.0 * tol),
                    hold_exit=max(0.12, 4.0 * tol),
                    bias_gain=bias_gain,
                )
            else:
                spikes = brain.get_action(current_angle, curr_vel)
            controller.step(spikes)
            new_angle = env.sim.data.qpos[0]

            # --- 保持判定ロジック ---
            error = abs(new_angle - brain.target_angle)
            if error < tol:  # 許容範囲内
                hold_steps += 1
            else:
                hold_steps = 0  # 範囲外に出たらリセット

            if step % 20 == 0:
                mode_name = "hold" if hold_mode else intent.get("mode", "reach") if use_hold_assist else "direct"
                print(f"Step: {step} | Angle: {new_angle:.2f} | Hold: {hold_steps}/{REQUIRED_HOLD} | mode={mode_name}")

            if hold_steps >= REQUIRED_HOLD:
                print(f"ターゲット保持成功！ 最終角度: {new_angle:.2f}")
                break

            if step > 3000:  # 保持を含めるため少し時間を伸ばす
                print("タイムアップ（目標未達または保持失敗）")
                break

            prev_angle = new_angle
    finally:
        if save_on_exit and not step > 3000:
            # brain.save_brain()
            pass

        controller.save()
        controller.close()
