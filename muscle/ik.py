from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class IKSpace(str, Enum):
    PLANAR_2D = "planar_2d"
    SPATIAL_3D = "spatial_3d"


@dataclass(frozen=True)
class IKRequest:
    hand: tuple[float, ...]
    elbow: tuple[float, ...] | None = None
    apply_rate_limit: bool = True


@dataclass(frozen=True)
class IKResponse:
    joint: Mapping[str, float]
    reachable: bool
    hand_error: float
    elbow_error: float | None
    clipped_hand: tuple[float, ...]


@dataclass(frozen=True)
class AbstractIKConfig(ABC):
    """Base type for IK configuration dataclasses."""


@dataclass(frozen=True)
class AbstractIKResult(ABC):
    """Base type for solver-native IK result dataclasses."""

    reachable: bool
    hand_error: float
    elbow_error: float | None


class AbstractIKSolver(ABC):
    """Shared IK interface for different solver backends."""

    space: IKSpace

    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def solve(self, request: IKRequest) -> IKResponse:
        pass

    @abstractmethod
    def forward(self, joint: Mapping[str, float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
        pass


class AbstractPlanarIKSolver(AbstractIKSolver, ABC):
    """Planar (2D) IK solver interface."""

    space: IKSpace = IKSpace.PLANAR_2D


class AbstractSpatialIKSolver(AbstractIKSolver, ABC):
    """Spatial (3D) IK solver interface."""

    space: IKSpace = IKSpace.SPATIAL_3D


__all__ = [
    "IKSpace",
    "IKRequest",
    "IKResponse",
    "AbstractIKConfig",
    "AbstractIKResult",
    "AbstractIKSolver",
    "AbstractPlanarIKSolver",
    "AbstractSpatialIKSolver",
]
