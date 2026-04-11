from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ik import IKResult


@dataclass
class BlendConfig:
    # IK contribution is implicit baseline; lambda scales SNN residual contribution.
    lambda_early: float = 0.2
    lambda_mid: float = 0.5
    lambda_late: float = 0.8
    shared_gain: float = 0.7

    def lambda_from_progress(self, progress: float) -> float:
        p = float(np.clip(progress, 0.0, 1.0))
        if p < 0.33:
            return self.lambda_early
        if p < 0.66:
            return self.lambda_mid
        return self.lambda_late


@dataclass
class ArmState:
    shoulder_angle: float
    elbow_angle: float
    shoulder_vel: float
    elbow_vel: float


class ArmHybridController:
    """Mixes IK baseline and SNN residual in actuator space.

    This class is intentionally lightweight for PoC and assumes ik_command and
    snn_residual are already aligned to actuator order.
    """

    def __init__(self, cfg: BlendConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else BlendConfig()

    def blend_commands(
        self,
        ik_command: np.ndarray,
        snn_residual: np.ndarray,
        *,
        progress: float,
        shared_indices: tuple[int, ...] = (),
    ) -> np.ndarray:
        lam = self.cfg.lambda_from_progress(progress)
        base = np.asarray(ik_command, dtype=float)
        res = np.asarray(snn_residual, dtype=float)
        if base.shape != res.shape:
            raise ValueError(f"Shape mismatch: ik_command{base.shape} vs snn_residual{res.shape}")

        out = base + lam * res
        if shared_indices:
            out = out.copy()
            out[list(shared_indices)] *= self.cfg.shared_gain
        return np.clip(out, 0.0, 1.0)

    def ik_reference_from_result(self, ik_result: IKResult) -> tuple[float, float]:
        return float(ik_result.shoulder), float(ik_result.elbow)


__all__ = ["BlendConfig", "ArmState", "ArmHybridController"]
