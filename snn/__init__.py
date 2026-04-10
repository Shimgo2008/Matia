"""SNN package public exports.

Keep this surface lightweight: abstractions + reusable train utilities.
"""

from .spike import AbstractLIFNeuron, AbstractMuscleSpikeLearner, AbstractSpikeLearner
from .train_common import (
    advance_angle_state,
    build_failure_weights,
    get_angle,
    nearest_hard_target,
    randomize_initial_pose,
    sample_target,
    schedule_value,
)

__all__ = [
    "AbstractLIFNeuron",
    "AbstractSpikeLearner",
    "AbstractMuscleSpikeLearner",
    "get_angle",
    "advance_angle_state",
    "randomize_initial_pose",
    "sample_target",
    "nearest_hard_target",
    "build_failure_weights",
    "schedule_value",
]
