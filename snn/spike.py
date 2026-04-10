from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

import numpy as np
import json


class AbstractLIFNeuron(ABC):
    def __init__(self, weight_dim: int, threshold: float = 1.0, decay: float = 0.95):
        self.weights = np.random.uniform(0.1, 0.3, size=weight_dim)
        self.threshold = threshold
        self.decay = decay
        self.potential = 0.0

    @abstractmethod
    def update(self, stimuli: np.ndarray) -> float:
        pass

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        pass

    @abstractmethod
    def reset_state(self):
        pass

    @staticmethod
    def safe_scalar(
        value: float,
        nan_val: float = 0.0,
        posinf_val: float = 0.0,
        neginf_val: float = 0.0,
    ) -> float:
        return float(np.nan_to_num(value, nan=nan_val, posinf=posinf_val, neginf=neginf_val))

    @staticmethod
    def safe_array(
        values: Sequence[float] | np.ndarray,
        nan_val: float = 0.0,
        posinf_val: float = 0.0,
        neginf_val: float = 0.0,
        min_clip: float | None = None,
        max_clip: float | None = None,
    ) -> np.ndarray:
        arr = np.nan_to_num(np.asarray(values, dtype=float), nan=nan_val, posinf=posinf_val, neginf=neginf_val)
        if min_clip is not None or max_clip is not None:
            lo = -np.inf if min_clip is None else min_clip
            hi = np.inf if max_clip is None else max_clip
            arr = np.clip(arr, lo, hi)
        return arr

    @staticmethod
    def apply_weight_homeostasis(
        weights: Sequence[float] | np.ndarray,
        decay_rate: float,
        homeostasis_rate: float,
        target: float,
        min_w: float,
        max_w: float,
    ) -> np.ndarray:
        safe_w = AbstractLIFNeuron.safe_array(weights, nan_val=target, posinf_val=max_w, neginf_val=min_w)
        safe_w -= decay_rate * safe_w
        safe_w += homeostasis_rate * (target - safe_w)
        return np.clip(safe_w, min_w, max_w)


class AbstractSpikeLearner(ABC):
    def __init__(self, input_dim: int | None = None, output_dim: int | None = None):
        self.input_dim = input_dim
        self.output_dim = output_dim

    @abstractmethod
    def set_target(self, angle: float) -> None:
        pass

    @abstractmethod
    def get_action(self, current_angle: float, velocity: float) -> np.ndarray:
        pass

    @abstractmethod
    def get_intent(self, current_angle: float, velocity: float) -> Mapping[str, Any]:
        pass

    @abstractmethod
    def update_weights(
        self,
        current_angle: float,
        velocity: float,
        last_spikes: Sequence[float] | np.ndarray,
        reward_signal: float,
    ) -> None:
        pass

    @abstractmethod
    def supervised_update(
        self,
        current_angle: float,
        velocity: float,
        target_spikes: Sequence[float] | np.ndarray,
        lr: float = 0.02,
    ) -> None:
        pass

    @abstractmethod
    def save_brain(self, filepath: str = "final_brain_model.json") -> None:
        pass

    @abstractmethod
    def load_brain(self, filepath: str = "final_brain_model.json") -> None:
        pass

    @abstractmethod
    def reset_dynamics(self, reset_traces: bool = False) -> None:
        pass

    @staticmethod
    def reset_neuron_states(neurons: Sequence[AbstractLIFNeuron]) -> None:
        for neuron in neurons:
            neuron.reset_state()

    @staticmethod
    def safe_scalar(
        value: float,
        nan_val: float = 0.0,
        posinf_val: float = 0.0,
        neginf_val: float = 0.0,
    ) -> float:
        return AbstractLIFNeuron.safe_scalar(
            value,
            nan_val=nan_val,
            posinf_val=posinf_val,
            neginf_val=neginf_val,
        )

    @staticmethod
    def safe_array(
        values: Sequence[float] | np.ndarray,
        nan_val: float = 0.0,
        posinf_val: float = 0.0,
        neginf_val: float = 0.0,
        min_clip: float | None = None,
        max_clip: float | None = None,
    ) -> np.ndarray:
        return AbstractLIFNeuron.safe_array(
            values,
            nan_val=nan_val,
            posinf_val=posinf_val,
            neginf_val=neginf_val,
            min_clip=min_clip,
            max_clip=max_clip,
        )

    @staticmethod
    def safe_trace(trace: Sequence[float] | np.ndarray, trace_min: float, trace_max: float) -> np.ndarray:
        return AbstractLIFNeuron.safe_array(
            trace,
            nan_val=0.0,
            posinf_val=trace_max,
            neginf_val=trace_min,
            min_clip=trace_min,
            max_clip=trace_max,
        )

    @staticmethod
    def safe_vector(
        values: Sequence[float] | np.ndarray,
        nan_val: float = 0.0,
        posinf_val: float = 1.0,
        neginf_val: float = 0.0,
        min_clip: float = 0.0,
        max_clip: float = 1.0,
    ) -> np.ndarray:
        return AbstractLIFNeuron.safe_array(
            values,
            nan_val=nan_val,
            posinf_val=posinf_val,
            neginf_val=neginf_val,
            min_clip=min_clip,
            max_clip=max_clip,
        )

    @staticmethod
    def safe_json_dump(filepath: str, data: Mapping[str, Any]) -> None:
        with open(filepath, "w") as f:
            json.dump(data, f, indent=4, allow_nan=False)


class AbstractMuscleSpikeLearner(AbstractSpikeLearner):
    """筋肉制御を前提としたSpikeLearnerの共通基盤。"""

    def __init__(self, num_muscles: int = 6, sensors_per_type: int = 64, sensor_channels: int = 2):
        input_dim = int(sensors_per_type) * int(sensor_channels)
        super().__init__(input_dim=input_dim, output_dim=int(num_muscles))
        self.num_muscles = int(num_muscles)
        self.sensors_per_type = int(sensors_per_type)
        self.sensor_channels = int(sensor_channels)
        self.num_sensors = input_dim
        self.EXTENSORS: list[int] = []
        self.FLEXORS: list[int] = []

    def set_muscle_groups(self, extensors: Sequence[int], flexors: Sequence[int]) -> None:
        ext = sorted({int(i) for i in extensors})
        flx = sorted({int(i) for i in flexors})
        if not ext or not flx:
            raise ValueError("extensors and flexors must be non-empty")
        if any(i < 0 or i >= self.num_muscles for i in ext + flx):
            raise ValueError("muscle index out of range")
        if set(ext) & set(flx):
            raise ValueError("extensors and flexors must be disjoint")
        self.EXTENSORS = ext
        self.FLEXORS = flx

    def muscle_map(self) -> dict[str, list[int]]:
        return {"extensors": list(self.EXTENSORS), "flexors": list(self.FLEXORS)}

    def muscle_group_levels(self, spikes: Sequence[float] | np.ndarray) -> tuple[float, float]:
        arr = np.asarray(spikes, dtype=float)
        return float(np.sum(arr[self.EXTENSORS])), float(np.sum(arr[self.FLEXORS]))

    def apply_reciprocal_inhibition(
        self,
        spikes: Sequence[float] | np.ndarray,
        error: float,
        velocity: float,
        deadband: float = 0.02,
    ) -> np.ndarray:
        gated = np.asarray(spikes, dtype=float).copy()
        ext_level, flex_level = self.muscle_group_levels(gated)
        if ext_level > 0 and flex_level > 0:
            if error > deadband:
                gated[self.EXTENSORS] = 0.0
            elif error < -deadband:
                gated[self.FLEXORS] = 0.0
            else:
                if velocity > 0:
                    gated[self.FLEXORS] = 0.0
                else:
                    gated[self.EXTENSORS] = 0.0
        return gated
