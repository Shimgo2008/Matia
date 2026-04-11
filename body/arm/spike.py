from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass
class ArmStateVector:
    shoulder_yaw: float
    shoulder_pitch: float
    shoulder_roll: float
    elbow: float
    shoulder_yaw_vel: float
    shoulder_pitch_vel: float
    shoulder_roll_vel: float
    elbow_vel: float


@dataclass
class ArmTargetVector:
    shoulder_yaw: float
    shoulder_pitch: float
    shoulder_roll: float
    elbow: float


class ArmSpikeLearner:
    """Lightweight residual learner for 2DoF arm control.

    The model intentionally stays simple for PoC: a linear policy with tanh output,
    trained by reward-weighted updates and optional supervised warmup.
    """

    def __init__(
        self,
        output_dim: int,
        seed: int = 42,
        *,
        residual_scale: float = 0.25,
        zero_init: bool = False,
    ) -> None:
        self.output_dim = int(output_dim)
        self.feature_dim = 17
        self.rng = np.random.default_rng(seed)
        if zero_init:
            self.weights = np.zeros((self.output_dim, self.feature_dim), dtype=float)
        else:
            self.weights = self.rng.uniform(-0.12, 0.12, size=(self.output_dim, self.feature_dim))
        self.bias = np.zeros(self.output_dim, dtype=float)
        self.last_features = np.zeros(self.feature_dim, dtype=float)
        self.last_residual = np.zeros(self.output_dim, dtype=float)
        self.residual_scale = float(np.clip(residual_scale, 0.01, 1.0))

    def _features(self, state: ArmStateVector, target: ArmTargetVector) -> np.ndarray:
        err_yaw = float(target.shoulder_yaw - state.shoulder_yaw)
        err_pitch = float(target.shoulder_pitch - state.shoulder_pitch)
        err_roll = float(target.shoulder_roll - state.shoulder_roll)
        err_el = float(target.elbow - state.elbow)
        return np.asarray(
            [
                1.0,
                state.shoulder_yaw,
                state.shoulder_pitch,
                state.shoulder_roll,
                state.elbow,
                state.shoulder_yaw_vel,
                state.shoulder_pitch_vel,
                state.shoulder_roll_vel,
                state.elbow_vel,
                err_yaw,
                err_pitch,
                err_roll,
                err_el,
                abs(err_yaw),
                abs(err_pitch),
                abs(err_roll),
                abs(err_el),
            ],
            dtype=float,
        )

    def get_action(self, state: ArmStateVector, target: ArmTargetVector) -> np.ndarray:
        feats = self._features(state, target)
        raw = self.weights @ feats + self.bias
        residual = self.residual_scale * np.tanh(raw)
        self.last_features = feats
        self.last_residual = residual
        return residual

    def get_intent(self, state: ArmStateVector, target: ArmTargetVector) -> Mapping[str, Any]:
        err = np.array(
            [
                target.shoulder_yaw - state.shoulder_yaw,
                target.shoulder_pitch - state.shoulder_pitch,
                target.shoulder_roll - state.shoulder_roll,
                target.elbow - state.elbow,
            ],
            dtype=float,
        )
        mode = "hold" if float(np.linalg.norm(err)) < 0.06 else "reach"
        return {
            "mode": mode,
            "residual": self.last_residual.tolist(),
            "joint_error_norm": float(np.linalg.norm(err)),
        }

    def update_weights(
        self,
        state: ArmStateVector,
        target: ArmTargetVector,
        executed_residual: np.ndarray,
        reward_signal: float,
        lr: float = 0.004,
    ) -> None:
        feats = self._features(state, target)
        residual = np.asarray(executed_residual, dtype=float)
        reward = float(np.clip(reward_signal, -4.0, 4.0))
        # Reward-weighted Hebbian style update keeps the PoC stable and fast.
        grad = np.outer(np.clip(residual, -1.0, 1.0), feats)
        self.weights += float(lr) * reward * grad
        self.bias += float(lr) * reward * np.clip(residual, -1.0, 1.0)
        self.weights = np.clip(self.weights, -1.2, 1.2)
        self.bias = np.clip(self.bias, -0.8, 0.8)

    def supervised_update(
        self,
        state: ArmStateVector,
        target: ArmTargetVector,
        target_residual: np.ndarray,
        lr: float = 0.01,
    ) -> None:
        feats = self._features(state, target)
        pred = np.tanh(self.weights @ feats + self.bias)
        err = np.asarray(target_residual, dtype=float) - pred
        self.weights += float(lr) * np.outer(err, feats)
        self.bias += float(lr) * err
        self.weights = np.clip(self.weights, -1.2, 1.2)
        self.bias = np.clip(self.bias, -0.8, 0.8)

    def reset_dynamics(self, reset_traces: bool = False) -> None:
        _ = reset_traces
        self.last_features.fill(0.0)
        self.last_residual.fill(0.0)

    def save_brain(self, filepath: str) -> None:
        data = {
            "output_dim": self.output_dim,
            "feature_dim": self.feature_dim,
            "weights": self.weights.tolist(),
            "bias": self.bias.tolist(),
            "residual_scale": self.residual_scale,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_brain(self, filepath: str) -> None:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        loaded_output_dim = int(data["output_dim"])
        loaded_feature_dim = int(data["feature_dim"])
        loaded_weights = np.asarray(data["weights"], dtype=float)
        loaded_bias = np.asarray(data["bias"], dtype=float)

        if loaded_output_dim != self.output_dim:
            # Keep runtime output_dim aligned with the current actuator count.
            out_dim = min(self.output_dim, loaded_output_dim)
        else:
            out_dim = self.output_dim

        if loaded_feature_dim == self.feature_dim and loaded_output_dim == self.output_dim:
            self.weights = loaded_weights
            self.bias = loaded_bias
        else:
            # Legacy brains (e.g. 2DoF) are projected into the current feature space.
            new_w = np.zeros((self.output_dim, self.feature_dim), dtype=float)
            copy_out = min(out_dim, loaded_weights.shape[0])
            copy_feat = min(self.feature_dim, loaded_weights.shape[1])
            new_w[:copy_out, :copy_feat] = loaded_weights[:copy_out, :copy_feat]
            self.weights = new_w

            new_b = np.zeros(self.output_dim, dtype=float)
            copy_b = min(self.output_dim, loaded_bias.shape[0])
            new_b[:copy_b] = loaded_bias[:copy_b]
            self.bias = new_b

        self.residual_scale = float(np.clip(data.get("residual_scale", 0.25), 0.01, 1.0))
        self.last_features = np.zeros(self.feature_dim, dtype=float)
        self.last_residual = np.zeros(self.output_dim, dtype=float)


__all__ = ["ArmSpikeLearner", "ArmStateVector", "ArmTargetVector"]
