"""Compatibility wrapper for elbow training.

Concrete training logic lives in body.arm.elbow.train.
"""

from body.arm.elbow import train as elbow_train
from snn import train_common

_FORWARDED_NAMES = (
    "HARD_TARGETS",
    "HOLD_TOL_SCHEDULE",
    "PHASE_ENTER_GAIN",
    "PHASE_EXIT_GAIN",
    "PRIORITY_HARD_TARGETS",
    "SPIKE_COST_GAIN",
    "SPIKE_COST_HOLD_MULT",
    "MAX_WEIGHT_RATIO",
    "evaluate_brain",
    "evaluate_hold_benchmark",
    "main",
    "pretrain_with_teacher",
    "train_step",
)

_COMMON_NAMES = (
    "get_angle",
    "advance_angle_state",
    "randomize_initial_pose",
    "sample_target",
    "nearest_hard_target",
    "build_failure_weights",
    "schedule_value",
)


def __getattr__(name: str):
    if name in _FORWARDED_NAMES:
        return getattr(elbow_train, name)
    if name in _COMMON_NAMES:
        return getattr(train_common, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    elbow_train.main(total_episodes=300)
