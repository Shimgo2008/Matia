from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Literal, cast


Branch = Literal["up", "down"]


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class IKConfig:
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


@dataclass
class IKResult:
    target_x: float
    target_y: float
    clipped_x: float
    clipped_y: float
    reachable: bool
    shoulder: float
    elbow: float
    branch: Branch


class PlanarArmIK:
    def __init__(self, cfg: IKConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else IKConfig()
        self.prev_q: tuple[float, float] | None = None

    def forward(self, shoulder: float, elbow: float) -> tuple[float, float]:
        x = self.cfg.l1 * math.cos(shoulder) + self.cfg.l2 * math.cos(shoulder + elbow)
        y = self.cfg.l1 * math.sin(shoulder) + self.cfg.l2 * math.sin(shoulder + elbow)
        return x, y

    def reset(self) -> None:
        self.prev_q = None

    def solve(
        self,
        target_x: float,
        target_y: float,
        *,
        prefer_branch: Branch | None = None,
        apply_rate_limit: bool = True,
    ) -> IKResult:
        cx, cy, reachable = self._clip_to_workspace(target_x, target_y)
        candidates = self._candidate_solutions(cx, cy)
        if not candidates:
            # Should be rare due to clipping; fallback keeps safe default.
            q = self.prev_q if self.prev_q is not None else (0.0, 0.0)
            return IKResult(
                target_x=target_x,
                target_y=target_y,
                clipped_x=cx,
                clipped_y=cy,
                reachable=False,
                shoulder=q[0],
                elbow=q[1],
                branch="down",
            )

        branch, q_target = self._select_candidate(candidates, prefer_branch=prefer_branch)
        q_out = q_target
        if apply_rate_limit and self.prev_q is not None:
            q_out = self._rate_limit(self.prev_q, q_target)

        self.prev_q = q_out
        return IKResult(
            target_x=target_x,
            target_y=target_y,
            clipped_x=cx,
            clipped_y=cy,
            reachable=reachable,
            shoulder=q_out[0],
            elbow=q_out[1],
            branch=branch,
        )

    def _clip_to_workspace(self, x: float, y: float) -> tuple[float, float, bool]:
        r = math.hypot(x, y)
        r_min = abs(self.cfg.l1 - self.cfg.l2) + 1e-6
        r_max = (self.cfg.l1 + self.cfg.l2) - 1e-6
        if r < 1e-12:
            # Keep angle well-defined near origin.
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

    def _select_candidate(
        self,
        candidates: list[tuple[Branch, tuple[float, float]]],
        *,
        prefer_branch: Branch | None,
    ) -> tuple[Branch, tuple[float, float]]:
        if prefer_branch is not None:
            for branch, q in candidates:
                if branch == prefer_branch:
                    return branch, q

        if self.prev_q is None:
            return candidates[0]

        prev_q = self.prev_q
        if prev_q is None:
            return candidates[0]

        def cost(q: tuple[float, float]) -> float:
            ds = _wrap_pi(q[0] - prev_q[0])
            de = _wrap_pi(q[1] - prev_q[1])
            return ds * ds + de * de

        return min(candidates, key=lambda item: cost(item[1]))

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


def _parse_xy(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError("target must be 'x,y'")
    return float(parts[0]), float(parts[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-1 PoC planar shoulder+elbow IK")
    parser.add_argument("--target", type=str, default="0.35,0.10", help="Target end-effector point 'x,y'")
    parser.add_argument("--steps", type=int, default=1, help="Repeat solve N times (for continuity test)")
    parser.add_argument("--prefer-branch", choices=["up", "down"], default=None)
    parser.add_argument("--no-rate-limit", action="store_true")
    args = parser.parse_args()

    tx, ty = _parse_xy(args.target)
    solver = PlanarArmIK()

    for i in range(max(1, args.steps)):
        result = solver.solve(
            tx,
            ty,
            prefer_branch=args.prefer_branch,
            apply_rate_limit=not args.no_rate_limit,
        )
        fx, fy = solver.forward(result.shoulder, result.elbow)
        err = math.hypot(result.clipped_x - fx, result.clipped_y - fy)
        print(
            f"step={i:02d} reachable={result.reachable} branch={result.branch} "
            f"target=({result.target_x:.3f},{result.target_y:.3f}) "
            f"clipped=({result.clipped_x:.3f},{result.clipped_y:.3f}) "
            f"q=({result.shoulder:.3f},{result.elbow:.3f}) "
            f"fk=({fx:.3f},{fy:.3f}) err={err:.6f}"
        )


if __name__ == "__main__":
    main()
