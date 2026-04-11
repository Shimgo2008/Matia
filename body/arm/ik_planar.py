from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Mapping, cast

from muscle.ik import AbstractIKConfig, AbstractIKResult, AbstractPlanarIKSolver, IKRequest, IKResponse


Branch = Literal["up", "down"]


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class IKConfig(AbstractIKConfig):
    # Link lengths for shoulder->elbow and elbow->hand in meters.
    l1: float = 0.30
    l2: float = 0.25
    # Conservative default joint ranges for PoC.
    shoulder_min: float = -2.2
    shoulder_max: float = 2.2
    elbow_min: float = -2.6
    elbow_max: float = 2.6
    # Max change per solve step (rad) for continuity.
    max_joint_step: float = 0.20
    # 3-point weighted objective defaults.
    hand_weight: float = 1.0
    elbow_weight: float = 0.25


@dataclass(frozen=True)
class IKResult(AbstractIKResult):
    target_hand: tuple[float, float]
    clipped_hand: tuple[float, float]
    target_elbow: tuple[float, float] | None
    reachable: bool
    shoulder: float
    elbow: float
    branch: Branch
    hand_error: float
    elbow_error: float | None


class PlanarArmIK:
    def __init__(self, cfg: IKConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else IKConfig()
        self.prev_q: tuple[float, float] | None = None

    def reset(self) -> None:
        self.prev_q = None

    def forward(self, shoulder: float, elbow: float) -> tuple[tuple[float, float], tuple[float, float]]:
        ex = self.cfg.l1 * math.cos(shoulder)
        ey = self.cfg.l1 * math.sin(shoulder)
        hx = ex + self.cfg.l2 * math.cos(shoulder + elbow)
        hy = ey + self.cfg.l2 * math.sin(shoulder + elbow)
        return (ex, ey), (hx, hy)

    def solve_hand_only(
        self,
        hand_x: float,
        hand_y: float,
        *,
        prefer_branch: Branch | None = None,
        apply_rate_limit: bool = True,
    ) -> IKResult:
        return self.solve_3point(
            hand_x=hand_x,
            hand_y=hand_y,
            elbow_ref=None,
            prefer_branch=prefer_branch,
            apply_rate_limit=apply_rate_limit,
        )

    def solve_3point(
        self,
        hand_x: float,
        hand_y: float,
        *,
        elbow_ref: tuple[float, float] | None,
        prefer_branch: Branch | None = None,
        apply_rate_limit: bool = True,
    ) -> IKResult:
        cx, cy, reachable = self._clip_to_workspace(hand_x, hand_y)
        candidates = self._candidate_solutions(cx, cy)

        if not candidates:
            q = self.prev_q if self.prev_q is not None else (0.0, 0.0)
            (ex, ey), (hx, hy) = self.forward(q[0], q[1])
            hand_err = math.hypot(cx - hx, cy - hy)
            elbow_err = math.hypot(ex - elbow_ref[0], ey - elbow_ref[1]) if elbow_ref is not None else None
            return IKResult(
                target_hand=(hand_x, hand_y),
                clipped_hand=(cx, cy),
                target_elbow=elbow_ref,
                reachable=False,
                shoulder=q[0],
                elbow=q[1],
                branch="down",
                hand_error=hand_err,
                elbow_error=elbow_err,
            )

        branch, q_target = self._select_candidate(candidates, elbow_ref=elbow_ref, prefer_branch=prefer_branch)
        q_out = q_target
        if apply_rate_limit and self.prev_q is not None:
            q_out = self._rate_limit(self.prev_q, q_target)

        self.prev_q = q_out
        (ex, ey), (hx, hy) = self.forward(q_out[0], q_out[1])
        hand_err = math.hypot(cx - hx, cy - hy)
        elbow_err = math.hypot(ex - elbow_ref[0], ey - elbow_ref[1]) if elbow_ref is not None else None

        return IKResult(
            target_hand=(hand_x, hand_y),
            clipped_hand=(cx, cy),
            target_elbow=elbow_ref,
            reachable=reachable,
            shoulder=q_out[0],
            elbow=q_out[1],
            branch=branch,
            hand_error=hand_err,
            elbow_error=elbow_err,
        )

    def _clip_to_workspace(self, x: float, y: float) -> tuple[float, float, bool]:
        r = math.hypot(x, y)
        r_min = abs(self.cfg.l1 - self.cfg.l2) + 1e-6
        r_max = (self.cfg.l1 + self.cfg.l2) - 1e-6

        if r < 1e-12:
            return r_min, 0.0, False
        if r < r_min:
            scale = r_min / r
            return x * scale, y * scale, False
        if r > r_max:
            scale = r_max / r
            return x * scale, y * scale, False
        return x, y, True

    def _candidate_solutions(self, x: float, y: float) -> list[tuple[Branch, tuple[float, float]]]:
        l1 = self.cfg.l1
        l2 = self.cfg.l2
        c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        c2 = _clamp(c2, -1.0, 1.0)
        s2 = math.sqrt(max(0.0, 1.0 - c2 * c2))

        out: list[tuple[Branch, tuple[float, float]]] = []
        for branch_raw, s2_signed in (("up", +s2), ("down", -s2)):
            branch = cast(Branch, branch_raw)
            elbow = math.atan2(s2_signed, c2)
            k1 = l1 + l2 * c2
            k2 = l2 * s2_signed
            shoulder = math.atan2(y, x) - math.atan2(k2, k1)

            shoulder = _wrap_pi(shoulder)
            elbow = _wrap_pi(elbow)
            shoulder = _clamp(shoulder, self.cfg.shoulder_min, self.cfg.shoulder_max)
            elbow = _clamp(elbow, self.cfg.elbow_min, self.cfg.elbow_max)
            out.append((branch, (shoulder, elbow)))
        return out

    def _candidate_cost(
        self,
        q: tuple[float, float],
        *,
        elbow_ref: tuple[float, float] | None,
        prev_q: tuple[float, float] | None,
    ) -> float:
        (ex, ey), (hx, hy) = self.forward(q[0], q[1])
        hand_cost = self.cfg.hand_weight * (hx * hx + hy * hy) * 0.0
        elbow_cost = 0.0
        if elbow_ref is not None:
            elbow_cost = self.cfg.elbow_weight * ((ex - elbow_ref[0]) ** 2 + (ey - elbow_ref[1]) ** 2)

        continuity_cost = 0.0
        if prev_q is not None:
            ds = _wrap_pi(q[0] - prev_q[0])
            de = _wrap_pi(q[1] - prev_q[1])
            continuity_cost = 0.5 * (ds * ds + de * de)

        return hand_cost + elbow_cost + continuity_cost

    def _select_candidate(
        self,
        candidates: list[tuple[Branch, tuple[float, float]]],
        *,
        elbow_ref: tuple[float, float] | None,
        prefer_branch: Branch | None,
    ) -> tuple[Branch, tuple[float, float]]:
        if prefer_branch is not None:
            for branch, q in candidates:
                if branch == prefer_branch:
                    return branch, q

        prev_q = self.prev_q
        return min(
            candidates,
            key=lambda item: self._candidate_cost(item[1], elbow_ref=elbow_ref, prev_q=prev_q),
        )

    def _rate_limit(self, q_prev: tuple[float, float], q_target: tuple[float, float]) -> tuple[float, float]:
        ds = _wrap_pi(q_target[0] - q_prev[0])
        de = _wrap_pi(q_target[1] - q_prev[1])
        step = self.cfg.max_joint_step
        ds = _clamp(ds, -step, step)
        de = _clamp(de, -step, step)

        shoulder = _wrap_pi(q_prev[0] + ds)
        elbow = _wrap_pi(q_prev[1] + de)
        shoulder = _clamp(shoulder, self.cfg.shoulder_min, self.cfg.shoulder_max)
        elbow = _clamp(elbow, self.cfg.elbow_min, self.cfg.elbow_max)
        return shoulder, elbow


class PlanarIKAdapter(AbstractPlanarIKSolver):
    """Concrete planar IK adapter for arm control."""

    def __init__(self, cfg: IKConfig | None = None) -> None:
        self._solver = PlanarArmIK(cfg)

    def reset(self) -> None:
        self._solver.reset()

    def solve(self, request: IKRequest) -> IKResponse:
        if len(request.hand) != 2:
            raise ValueError("PlanarIKAdapter expects hand target with 2 values (x, y)")
        elbow_ref = None
        if request.elbow is not None:
            if len(request.elbow) != 2:
                raise ValueError("PlanarIKAdapter expects elbow target with 2 values (x, y)")
            elbow_ref = (float(request.elbow[0]), float(request.elbow[1]))

        result = self._solver.solve_3point(
            hand_x=float(request.hand[0]),
            hand_y=float(request.hand[1]),
            elbow_ref=elbow_ref,
            apply_rate_limit=bool(request.apply_rate_limit),
        )
        return IKResponse(
            joint={
                "shoulder": float(result.shoulder),
                "elbow": float(result.elbow),
            },
            reachable=bool(result.reachable),
            hand_error=float(result.hand_error),
            elbow_error=None if result.elbow_error is None else float(result.elbow_error),
            clipped_hand=(float(result.clipped_hand[0]), float(result.clipped_hand[1])),
        )

    def forward(self, joint: Mapping[str, float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
        shoulder = float(joint.get("shoulder", 0.0))
        elbow = float(joint.get("elbow", 0.0))
        p_elbow, p_hand = self._solver.forward(shoulder=shoulder, elbow=elbow)
        return (float(p_elbow[0]), float(p_elbow[1])), (float(p_hand[0]), float(p_hand[1]))


__all__ = [
    "Branch",
    "IKConfig",
    "IKResult",
    "PlanarArmIK",
    "PlanarIKAdapter",
]
