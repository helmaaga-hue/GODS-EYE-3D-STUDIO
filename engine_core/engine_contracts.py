"""Shared interfaces for the GOD'S EYE engine architecture.

These are extension contracts, not implementations of the eight engines.
Python 3.11+
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class EngineState(str, Enum):
    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass(slots=True)
class EngineInfo:
    engine_id: str
    display_name: str
    version: str = "0.1.0"
    state: EngineState = EngineState.CREATED
    capabilities: tuple[str, ...] = ()


@dataclass(slots=True)
class ProjectContext:
    """Shared project context. Physical dimensions are always millimetres."""
    project_id: str
    workpiece_length_mm: float
    workpiece_width_mm: float
    relief_height_mm: float
    base_thickness_mm: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EngineResult:
    ok: bool
    message: str = ""
    data: Any = None
    warnings: tuple[str, ...] = ()


class Engine(ABC):
    """Base contract implemented by each independent engine."""

    info: EngineInfo

    @abstractmethod
    def initialize(self, config: Mapping[str, Any] | None = None) -> EngineResult:
        """Load resources and validate configuration."""
        raise NotImplementedError

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources safely."""
        raise NotImplementedError

    def health_check(self) -> EngineResult:
        return EngineResult(
            ok=self.info.state in (EngineState.READY, EngineState.RUNNING),
            message=f"{self.info.engine_id}: {self.info.state.value}",
        )
