"""Coordinator connecting the eight GOD'S EYE engine workflows."""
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
    """Coordinates real shared state, event flow, and stale-product invalidation."""
    def __init__(self, project: SharedProjectState, event_bus: EventBus | None = None) -> None:
        self.project = project
        self.events = event_bus or EventBus()
        self.nodes = {node.engine_id: node for node in DEPENDENCY_GRAPH}
        self._handlers: dict[str, list[Callable[[EngineEvent], None]]] = {k: [] for k in self.nodes}
        self._connect_default_dependencies()

    def _connect_default_dependencies(self) -> None:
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
        for engine_id in ("geometry", "preview", "cnc", "export"):
            self._dispatch(engine_id, event)

    def _invalidate_downstream(self, event: EngineEvent) -> None:
        self.project.preview_revision = -1
        self.project.export_revision = -1
        for engine_id in ("material_render", "preview", "cnc", "export"):
            self._dispatch(engine_id, event)

    def set_source_image(self, image: np.ndarray) -> None:
        self.project.set_source_image(image)
        self.events.publish(EngineEvent("source_image.updated", self.project.project_id,
                                         self.project.revision, {"shape": self.project.source_rgb.shape}))
        self.events.publish(EngineEvent("project.changed", self.project.project_id,
                                         self.project.revision, {"field": "source_rgb"}))

    def update_height_field(self, height_field: np.ndarray, *, origin: str = "unknown") -> int:
        revision = self.project.update_height_field(height_field, origin=origin)
        self.events.publish(EngineEvent("height_field.changed", self.project.project_id,
                                         revision, {"origin": origin}))
        self.events.publish(EngineEvent("project.changed", self.project.project_id,
                                         revision, {"field": "height_field"}))
        return revision

    def propose_ai_height(self, height_field: np.ndarray) -> int:
        self.project.set_ai_proposal(height_field)
        self.events.publish(EngineEvent("ai.height_proposed", self.project.project_id,
                                         self.project.revision,
                                         {"shape": self.project.proposed_height_field.shape}))
        return self.project.revision

    def discard_ai_proposal(self) -> None:
        self.project.discard_ai_proposal()
        self.events.publish(EngineEvent("ai.proposal_discarded", self.project.project_id,
                                         self.project.revision, {}))

    def apply_ai_proposal(self) -> int:
        proposal = self.project.proposed_height_field
        if proposal is None:
            raise RuntimeError("There is no AI proposal to apply")
        if self.project.proposal_revision != self.project.revision:
            self.project.discard_ai_proposal()
            raise RuntimeError("AI proposal is stale; generate it again before applying")
        accepted = proposal.copy()
        revision = self.update_height_field(accepted, origin="ai_approved")
        self.project.discard_ai_proposal()
        self.events.publish(EngineEvent("ai.proposal_applied", self.project.project_id,
                                         revision, {}))
        return revision

    def set_ai_mesh(self, mesh: Any) -> int:
        self.project.set_ai_mesh(mesh)
        self.events.publish(EngineEvent("ai.mesh_ready", self.project.project_id,
                                         self.project.revision,
                                         {"vertices": len(mesh.vertices), "faces": len(mesh.faces)}))
        self.events.publish(EngineEvent("project.changed", self.project.project_id,
                                         self.project.revision, {"field": "ai_mesh"}))
        return self.project.revision

    def build_geometry(self, *, max_resolution: int = 256, fit_mode: str = "contain") -> Any:
        if self.project.ai_mesh is None and self.project.height_field is None:
            raise RuntimeError("No AI mesh or height field is available")
        from engines.geometry import GeometryConfig, GeometryEngine
        config = GeometryConfig(
            length_mm=self.project.length_mm,
            width_mm=self.project.width_mm,
            relief_height_mm=self.project.relief_height_mm,
            base_thickness_mm=self.project.base_thickness_mm,
            max_resolution=max_resolution,
            fit_mode=fit_mode,
        )
        geometry_engine = GeometryEngine()
        if self.project.ai_mesh is not None:
            result = geometry_engine.build_from_mesh(self.project.ai_mesh, config)
        else:
            result = geometry_engine.build(self.project.height_field, config)
        self.project.mark_geometry_built(result.mesh, result.validation)
        self.events.publish(EngineEvent("geometry.built", self.project.project_id,
                                         self.project.revision, {"validation": result.validation}))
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
        report = {}
        for spec in ENGINE_CATALOG:
            if spec.engine_id not in self.nodes:
                report[spec.engine_id] = "missing"
            else:
                report[spec.engine_id] = f"connected | implementation={spec.status}"
        return report
