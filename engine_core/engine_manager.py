"""Lifecycle and registry for independent GOD'S EYE engines."""
from __future__ import annotations

from typing import Iterable

from .engine_contracts import Engine, EngineResult, EngineState


class EngineManager:
    def __init__(self) -> None:
        self._engines: dict[str, Engine] = {}

    def register(self, engine: Engine) -> None:
        key = engine.info.engine_id
        if key in self._engines:
            raise ValueError(f"Engine already registered: {key}")
        self._engines[key] = engine

    def get(self, engine_id: str) -> Engine:
        try:
            return self._engines[engine_id]
        except KeyError as exc:
            raise KeyError(f"Unknown engine: {engine_id}") from exc

    def list_engines(self) -> tuple[str, ...]:
        return tuple(sorted(self._engines))

    def initialize_all(self) -> dict[str, EngineResult]:
        results: dict[str, EngineResult] = {}
        for engine_id, engine in self._engines.items():
            try:
                result = engine.initialize()
                engine.info.state = EngineState.READY if result.ok else EngineState.ERROR
                results[engine_id] = result
            except Exception as exc:
                engine.info.state = EngineState.ERROR
                results[engine_id] = EngineResult(False, str(exc))
        return results

    def shutdown_all(self) -> None:
        for engine in reversed(tuple(self._engines.values())):
            try:
                engine.shutdown()
            finally:
                engine.info.state = EngineState.STOPPED
