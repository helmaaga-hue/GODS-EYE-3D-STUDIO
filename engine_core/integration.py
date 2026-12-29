"""Coordinator wiring the eight product engines through one project state and event bus.

This is the first executable integration layer. Optional engines can subscribe
without making optional dependencies mandatory for the base Windows app.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
import numpy as np

from .event_bus import EventBus, EngineEvent
from .shared_project import SharedProjectState
from .product_engine_catalog import ENGINE_CATALOG

@dataclass(frozen=True, slots=True)
class EngineNode:
    engine_id: str
    display_name: str
    consumes: tuple[str, ...]
    produces: tuple[str, ...]

DEPENDENCY_GRAPH = (
    EngineNode("ai", "AI Engine", ("source_rgb",), ("proposed_height_field", "subject_masks")),
    EngineNode("sculpt", "Sculpt Engine", ("height_field", "mask", "layers"), ("height_field", "mask")),
    EngineNode("geometry", "Geometry Engine", ("height_field", "dimensions"), ("mesh", "validation")),
    EngineNode("material_render", "Material & Render Engine", ("mesh", "material", "lights"), ("render",)),
    EngineNode("project", "Project Engine", ("all_editable_state", "history"), ("project_file", "recovery_point")),
    EngineNode("cnc", "CNC Engine", ("mesh", "machine_profile", "tooling"), ("machining_report",)),
    EngineNode("preview", "Preview Engine", ("mesh", "render"), ("interactive_preview",)),
    EngineNode("export", "Export Engine", ("validated_mesh", "format"), ("export_file",)),
)

class EngineCoordinator:
    """Coordinates invalidation and safe data flow; it does not fake missing engines."""
    def __init__(self, project: SharedProjectState, event_bus: EventBus | None = None) -> None:
        self.project = project
        self.events = event_bus or EventBus()
        self.nodes = {node.engine_id: node for node in DEPENDENCY_GRAPH}
        self._handlers: dict[str, list[Callable[[EngineEvent], None]]] = {k: [] for k in self.nodes}
        self._connect_default_dependencies()

    def _connect_default_dependencies(self) -> None:
        # A geometry change invalidates every downstream consumer.
        self.events.subscribe("height_field.changed", self._invalidate_geometry)
        self.events.subscribe("geometry.built", self._invalidate_downstream)
        self.events.subscribe("project.changed", self._notify_all)

    def register_handler(self, engine_id: str, callback: Callable[[EngineEvent], None]) -> None:
        if engine_id not in self.nodes:
            raise KeyError(f"Unknown engine: {engine_id}")
        self._handlers[engine_id].append(callback)

    def _notify_all(self, event: EngineEvent) -> None:
        for engine_id in self.nodes:
            self._dispatch(engine_id, event)

    def _dispatch(self, engine_id: str, event: EngineEvent) -> None:
        for callback in tuple(self._handlers[engine_id]):
            callback(event)

    def _invalidate_geometry(self, event: EngineEvent) -> None:
        self.project.mesh = None
        self.project.validation = None
        self.project.geometry_revision = -1
        self.project.preview_revision = -1
        self.project.export_revision = -1
        self._dispatch("geometry", event)
        self._dispatch("preview", event)
        self._dispatch("cnc", event)
        self._dispatch("export", event)

    def _invalidate_downstream(self, event: EngineEvent) -> None:
        self.project.preview_revision = -1
        self.project.export_revision = -1
        for engine_id in ("material_render", "preview", "cnc", "export"):
            self._dispatch(engine_id, event)

    def update_height_field(self, height_field: np.ndarray, *, origin: str = "unknown") -> int:
        revision = self.project.update_height_field(height_field, origin=origin)
        self.events.publish(EngineEvent("height_field.changed", self.project.project_id,
                                         revision, {"origin": origin}))
        self.events.publish(EngineEvent("project.changed", self.project.project_id,
                                         revision, {"field": "height_field"}))
        return revision

    def propose_ai_height(self, height_field: np.ndarray) -> int:
        # AI output is a proposal, never silently applied to hand-edited data.
        arr = np.asarray(height_field, dtype=np.float32)
        if arr.ndim != 2 or min(arr.shape) < 2 or not np.isfinite(arr).all():
            raise ValueError("AI proposal must be a finite 2D height field")
        self.events.publish(EngineEvent("ai.height_proposed", self.project.project_id,
                                         self.project.revision, {"height_field": arr.copy()}))
        return self.project.revision

    def build_geometry(self, *, max_resolution: int = 256, fit_mode: str = "contain") -> Any:
        if self.project.height_field is None:
            raise RuntimeError("No height field is available")
        from engines.geometry import GeometryConfig, GeometryEngine
        config = GeometryConfig(
            length_mm=self.project.length_mm,
            width_mm=self.project.width_mm,
            relief_height_mm=self.project.relief_height_mm,
            base_thickness_mm=self.project.base_thickness_mm,
            max_resolution=max_resolution,
            fit_mode=fit_mode,
        )
        result = GeometryEngine().build(self.project.height_field, config)
        self.project.mark_geometry_built(result.mesh, result.validation)
        event = EngineEvent("geometry.built", self.project.project_id,
                            self.project.revision, {"validation": result.validation})
        self.events.publish(event)
        return result

    def mark_preview_complete(self) -> None:
        self.project.mark_previewed()
        self.events.publish(EngineEvent("preview.updated", self.project.project_id,
                                         self.project.revision, {}))

    def require_export_approval(self) -> None:
        self.project.authorize_export()
        self.events.publish(EngineEvent("export.approval_required", self.project.project_id,
                                         self.project.revision, {"validation": self.project.validation}))

    def health_report(self) -> dict[str, str]:
        return {spec.engine_id: ("wired" if spec.engine_id in self.nodes else "missing")
                for spec in ENGINE_CATALOG}
