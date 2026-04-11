from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from muscle.ik import AbstractIKConfig, AbstractIKResult, AbstractSpatialIKSolver, IKRequest, IKResponse


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass(frozen=True)
class IK3DConfig(AbstractIKConfig):
    # Shoulder->elbow and elbow->hand segment lengths in meters.
    l1: float = 0.30
    l2: float = 0.25
    shoulder_yaw_min: float = -2.6
    shoulder_yaw_max: float = 2.6
    shoulder_pitch_min: float = -1.8
    shoulder_pitch_max: float = 2.4
    shoulder_roll_min: float = -2.3
    shoulder_roll_max: float = 2.3
    elbow_min: float = -2.6
    elbow_max: float = 2.6
    max_joint_step: float = 0.18
    hand_weight: float = 1.0
    elbow_weight: float = 0.25
    damping: float = 0.08
    max_iter: int = 14
    tol: float = 0.008


@dataclass(frozen=True)
class IK3DResult(AbstractIKResult):
    target_hand: tuple[float, float, float]
    clipped_hand: tuple[float, float, float]
    target_elbow: tuple[float, float, float] | None
    reachable: bool
    shoulder_yaw: float
    shoulder_pitch: float
    shoulder_roll: float
    elbow: float
    hand_error: float
    elbow_error: float | None


class SpatialArmIK:
    """Numerical 3D IK for shoulder(3) + elbow(1) using damped least squares."""

    def __init__(self, cfg: IK3DConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else IK3DConfig()
        self.prev_q: tuple[float, float, float, float] | None = None

    def reset(self) -> None:
        self.prev_q = None

    def _joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(
            [
                self.cfg.shoulder_yaw_min,
                self.cfg.shoulder_pitch_min,
                self.cfg.shoulder_roll_min,
                self.cfg.elbow_min,
            ],
            dtype=float,
        )
        hi = np.asarray(
            [
                self.cfg.shoulder_yaw_max,
                self.cfg.shoulder_pitch_max,
                self.cfg.shoulder_roll_max,
                self.cfg.elbow_max,
            ],
            dtype=float,
        )
        return lo, hi

    def _clamp_q(self, q: np.ndarray) -> np.ndarray:
        lo, hi = self._joint_limits()
        return np.clip(q, lo, hi)

    def _clip_to_workspace(self, target: np.ndarray) -> tuple[np.ndarray, bool]:
        r = float(np.linalg.norm(target))
        r_min = abs(self.cfg.l1 - self.cfg.l2) + 1e-6
        r_max = (self.cfg.l1 + self.cfg.l2) - 1e-6
        if r < 1e-12:
            return np.asarray([r_min, 0.0, 0.0], dtype=float), False
        if r < r_min:
            return target * (r_min / r), False
        if r > r_max:
            return target * (r_max / r), False
        return target, True

    def _orthonormal_basis(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up = np.asarray([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(up, direction))) > 0.95:
            up = np.asarray([0.0, 1.0, 0.0], dtype=float)
        v = np.cross(up, direction)
        v /= max(1e-9, float(np.linalg.norm(v)))
        w = np.cross(direction, v)
        w /= max(1e-9, float(np.linalg.norm(w)))
        return v, w

    def forward(
        self,
        shoulder_yaw: float,
        shoulder_pitch: float,
        shoulder_roll: float,
        elbow: float,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        u = np.asarray(
            [
                math.cos(shoulder_pitch) * math.cos(shoulder_yaw),
                math.cos(shoulder_pitch) * math.sin(shoulder_yaw),
                math.sin(shoulder_pitch),
            ],
            dtype=float,
        )
        u /= max(1e-9, float(np.linalg.norm(u)))
        v, w = self._orthonormal_basis(u)

        elbow_pos = self.cfg.l1 * u

        bend_dir = math.cos(shoulder_roll) * w + math.sin(shoulder_roll) * v
        bend_dir /= max(1e-9, float(np.linalg.norm(bend_dir)))
        fore_dir = math.cos(elbow) * u + math.sin(elbow) * bend_dir
        fore_dir /= max(1e-9, float(np.linalg.norm(fore_dir)))
        hand_pos = elbow_pos + self.cfg.l2 * fore_dir

        elbow_out = (float(elbow_pos[0]), float(elbow_pos[1]), float(elbow_pos[2]))
        hand_out = (float(hand_pos[0]), float(hand_pos[1]), float(hand_pos[2]))
        return elbow_out, hand_out

    def _residual(
        self,
        q: np.ndarray,
        *,
        hand_target: np.ndarray,
        elbow_ref: np.ndarray | None,
    ) -> np.ndarray:
        elbow_pos, hand_pos = self.forward(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        hand_vec = np.asarray(hand_pos, dtype=float) - hand_target
        terms = [self.cfg.hand_weight * hand_vec]
        if elbow_ref is not None:
            elbow_vec = np.asarray(elbow_pos, dtype=float) - elbow_ref
            terms.append(self.cfg.elbow_weight * elbow_vec)
        return np.concatenate(terms)

    def _jacobian(
        self,
        q: np.ndarray,
        *,
        hand_target: np.ndarray,
        elbow_ref: np.ndarray | None,
        eps: float = 1e-4,
    ) -> np.ndarray:
        r0 = self._residual(q, hand_target=hand_target, elbow_ref=elbow_ref)
        j = np.zeros((r0.shape[0], q.shape[0]), dtype=float)
        for col in range(q.shape[0]):
            q1 = q.copy()
            q1[col] += eps
            r1 = self._residual(q1, hand_target=hand_target, elbow_ref=elbow_ref)
            j[:, col] = (r1 - r0) / eps
        return j

    def _rate_limit(self, q_prev: np.ndarray, q_target: np.ndarray) -> np.ndarray:
        step = float(self.cfg.max_joint_step)
        dq = np.clip(q_target - q_prev, -step, step)
        return self._clamp_q(q_prev + dq)

    def solve_3point(
        self,
        hand_x: float,
        hand_y: float,
        hand_z: float,
        *,
        elbow_ref: tuple[float, float, float] | None,
        apply_rate_limit: bool = True,
    ) -> IK3DResult:
        hand_target_raw = np.asarray([hand_x, hand_y, hand_z], dtype=float)
        hand_target, reachable_workspace = self._clip_to_workspace(hand_target_raw)
        elbow_target = np.asarray(elbow_ref, dtype=float) if elbow_ref is not None else None

        if self.prev_q is not None:
            q = np.asarray(self.prev_q, dtype=float)
        else:
            yaw = math.atan2(hand_target[1], hand_target[0])
            radial = math.hypot(hand_target[0], hand_target[1])
            pitch = math.atan2(hand_target[2], radial)
            q = np.asarray([yaw, pitch, 0.0, 1.0], dtype=float)
            q = self._clamp_q(q)

        for _ in range(max(1, int(self.cfg.max_iter))):
            r = self._residual(q, hand_target=hand_target, elbow_ref=elbow_target)
            if float(np.linalg.norm(r)) < float(self.cfg.tol):
                break
            j = self._jacobian(q, hand_target=hand_target, elbow_ref=elbow_target)
            h = j.T @ j
            damp = (float(self.cfg.damping) ** 2) * np.eye(h.shape[0], dtype=float)
            g = j.T @ r
            try:
                dq = -np.linalg.solve(h + damp, g)
            except np.linalg.LinAlgError:
                dq = -0.25 * g
            q = self._clamp_q(q + dq)

        if apply_rate_limit and self.prev_q is not None:
            q = self._rate_limit(np.asarray(self.prev_q, dtype=float), q)

        self.prev_q = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        elbow_pos, hand_pos = self.forward(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        hand_error = float(np.linalg.norm(np.asarray(hand_pos, dtype=float) - hand_target))
        elbow_error = None
        if elbow_target is not None:
            elbow_error = float(np.linalg.norm(np.asarray(elbow_pos, dtype=float) - elbow_target))

        reachable = bool(reachable_workspace and hand_error < max(0.025, 2.0 * float(self.cfg.tol)))
        elbow_target_out = None
        if elbow_target is not None:
            elbow_target_out = (
                float(elbow_target[0]),
                float(elbow_target[1]),
                float(elbow_target[2]),
            )

        return IK3DResult(
            target_hand=(float(hand_target_raw[0]), float(hand_target_raw[1]), float(hand_target_raw[2])),
            clipped_hand=(float(hand_target[0]), float(hand_target[1]), float(hand_target[2])),
            target_elbow=elbow_target_out,
            reachable=reachable,
            shoulder_yaw=float(q[0]),
            shoulder_pitch=float(q[1]),
            shoulder_roll=float(q[2]),
            elbow=float(q[3]),
            hand_error=hand_error,
            elbow_error=elbow_error,
        )


class SpatialIKAdapter(AbstractSpatialIKSolver):
    """Concrete spatial IK adapter for arm control."""

    def __init__(self, cfg: IK3DConfig | None = None) -> None:
        self._solver = SpatialArmIK(cfg)

    def reset(self) -> None:
        self._solver.reset()

    def solve(self, request: IKRequest) -> IKResponse:
        if len(request.hand) != 3:
            raise ValueError("SpatialIKAdapter expects hand target with 3 values (x, y, z)")
        elbow_ref = None
        if request.elbow is not None:
            if len(request.elbow) != 3:
                raise ValueError("SpatialIKAdapter expects elbow target with 3 values (x, y, z)")
            elbow_ref = (
                float(request.elbow[0]),
                float(request.elbow[1]),
                float(request.elbow[2]),
            )

        result = self._solver.solve_3point(
            hand_x=float(request.hand[0]),
            hand_y=float(request.hand[1]),
            hand_z=float(request.hand[2]),
            elbow_ref=elbow_ref,
            apply_rate_limit=bool(request.apply_rate_limit),
        )
        return IKResponse(
            joint={
                "shoulder_yaw": float(result.shoulder_yaw),
                "shoulder_pitch": float(result.shoulder_pitch),
                "shoulder_roll": float(result.shoulder_roll),
                "elbow": float(result.elbow),
            },
            reachable=bool(result.reachable),
            hand_error=float(result.hand_error),
            elbow_error=None if result.elbow_error is None else float(result.elbow_error),
            clipped_hand=(
                float(result.clipped_hand[0]),
                float(result.clipped_hand[1]),
                float(result.clipped_hand[2]),
            ),
        )

    def forward(self, joint: Mapping[str, float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
        shoulder_yaw = float(joint.get("shoulder_yaw", 0.0))
        shoulder_pitch = float(joint.get("shoulder_pitch", 0.0))
        shoulder_roll = float(joint.get("shoulder_roll", 0.0))
        elbow = float(joint.get("elbow", 0.0))
        p_elbow, p_hand = self._solver.forward(
            shoulder_yaw=shoulder_yaw,
            shoulder_pitch=shoulder_pitch,
            shoulder_roll=shoulder_roll,
            elbow=elbow,
        )
        return (
            float(p_elbow[0]),
            float(p_elbow[1]),
            float(p_elbow[2]),
        ), (
            float(p_hand[0]),
            float(p_hand[1]),
            float(p_hand[2]),
        )


__all__ = [
    "IK3DConfig",
    "IK3DResult",
    "SpatialArmIK",
    "SpatialIKAdapter",
]
