"""Synchronous typed-by-convention event bus shared by all engines."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable

@dataclass(frozen=True, slots=True)
class EngineEvent:
    name: str
    project_id: str
    revision: int
    payload: dict[str, Any]

class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callable[[EngineEvent], None]]] = defaultdict(list)
        self._lock = RLock()

    def subscribe(self, event_name: str, callback: Callable[[EngineEvent], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers[event_name].append(callback)
        def unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers[event_name]:
                    self._subscribers[event_name].remove(callback)
        return unsubscribe

    def publish(self, event: EngineEvent) -> None:
        with self._lock:
            callbacks = tuple(self._subscribers.get(event.name, ())) + tuple(self._subscribers.get("*", ()))
        for callback in callbacks:
            callback(event)
