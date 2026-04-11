from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ArmActuatorGroups:
    shoulder_primary: tuple[str, ...]
    elbow_primary: tuple[str, ...]
    biarticular_shared: tuple[str, ...]

    @staticmethod
    def default() -> "ArmActuatorGroups":
        # Based on myoArmReachFixed-v0 inspection.
        shoulder = (
            "DELT1", "DELT2", "DELT3",
            "SUPSP", "INFSP", "SUBSC",
            "TMIN", "TMAJ",
            "PECM1", "PECM2", "PECM3",
            "LAT1", "LAT2", "LAT3",
            "CORB",
        )
        elbow = (
            "TRIlat", "TRImed", "ANC",
            "BIClong", "BICshort", "BRA", "BRD",
        )
        shared = ("TRIlong",)
        return ArmActuatorGroups(
            shoulder_primary=shoulder,
            elbow_primary=elbow,
            biarticular_shared=shared,
        )

    def validate(self) -> None:
        all_names = list(self.shoulder_primary) + list(self.elbow_primary) + list(self.biarticular_shared)
        dup = {name for name in all_names if all_names.count(name) > 1}
        if dup:
            raise ValueError(f"Duplicate actuator mapping found: {sorted(dup)}")

    def all_names(self) -> tuple[str, ...]:
        return self.shoulder_primary + self.elbow_primary + self.biarticular_shared


@dataclass
class ArmActuatorIndex:
    shoulder_primary: tuple[int, ...]
    elbow_primary: tuple[int, ...]
    biarticular_shared: tuple[int, ...]


def resolve_actuator_indices(actuator_names: Iterable[str], groups: ArmActuatorGroups | None = None) -> ArmActuatorIndex:
    g = groups if groups is not None else ArmActuatorGroups.default()
    g.validate()
    name_to_idx = {name: i for i, name in enumerate(actuator_names)}

    def pick(keys: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(name_to_idx[k] for k in keys if k in name_to_idx)

    return ArmActuatorIndex(
        shoulder_primary=pick(g.shoulder_primary),
        elbow_primary=pick(g.elbow_primary),
        biarticular_shared=pick(g.biarticular_shared),
    )


__all__ = ["ArmActuatorGroups", "ArmActuatorIndex", "resolve_actuator_indices"]
