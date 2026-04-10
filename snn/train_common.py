from __future__ import annotations

from typing import Any, Sequence
import random

import numpy as np


def get_angle(env: Any) -> float:
    return float(env.sim.data.qpos[0])


def advance_angle_state(curr_angle: float, new_angle: float, dt: float) -> tuple[float, float]:
    curr_vel = (new_angle - curr_angle) / dt
    return new_angle, curr_vel


def randomize_initial_pose(sim: Any, progress: float = 1.0) -> None:
    if hasattr(sim.env.sim, "data") and hasattr(sim.env.sim, "model"):
        jnt_min = float(sim.env.sim.model.jnt_range[0][0])
        jnt_max = float(sim.env.sim.model.jnt_range[0][1])
        jnt_mid = 0.5 * (jnt_min + jnt_max)
        jnt_range = jnt_max - jnt_min
        half_span = (0.20 + 0.30 * float(np.clip(progress, 0.0, 1.0))) * jnt_range
        low = max(jnt_min, jnt_mid - half_span)
        high = min(jnt_max, jnt_mid + half_span)
        init_angle = float(np.random.uniform(low, high))
        sim.env.sim.data.qpos[0] = init_angle
        sim.env.sim.data.qvel[0] = 0.0
        sim.env.sim.forward()


def sample_target(
    progress: float,
    hard_targets: Sequence[float],
    priority_hard_targets: set[float],
    failure_weights: np.ndarray | None = None,
) -> float:
    hard_prob = min(0.60, 0.35 + 0.25 * progress)
    if random.random() < hard_prob:
        if failure_weights is not None:
            base = float(np.random.choice(hard_targets, p=failure_weights))
        else:
            base = float(random.choice(hard_targets))
        jitter = 0.05 if base in priority_hard_targets else 0.08
        return float(np.clip(base + random.uniform(-jitter, jitter), 0.0, 2.1))
    return float(random.uniform(0.0, 2.1))


def nearest_hard_target(target: float, hard_targets: Sequence[float]) -> float:
    return float(min(hard_targets, key=lambda t: abs(float(target) - float(t))))


def build_failure_weights(
    target_failure_counts: dict[float, float],
    hard_targets: Sequence[float],
    max_weight_ratio: float,
) -> np.ndarray:
    counts = np.array([max(0.0, float(target_failure_counts[float(t)])) for t in hard_targets], dtype=float)
    if np.allclose(counts.sum(), 0.0):
        return np.ones(len(hard_targets), dtype=float) / float(len(hard_targets))

    raw = counts + 1e-6
    raw = raw / raw.sum()
    uniform = 1.0 / float(len(hard_targets))
    clipped = np.clip(raw, 0.0, max_weight_ratio * uniform)
    if np.allclose(clipped.sum(), 0.0):
        return np.ones(len(hard_targets), dtype=float) / float(len(hard_targets))
    return clipped / clipped.sum()


def schedule_value(progress: float, schedule: dict[float, float]) -> float:
    value = None
    for p in sorted(schedule.keys()):
        if progress >= p:
            value = schedule[p]
        else:
            break
    if value is None:
        return list(schedule.values())[0]
    return float(value)
