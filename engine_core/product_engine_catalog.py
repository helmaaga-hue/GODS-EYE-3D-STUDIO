"""Truthful capability catalog for the eight GOD'S EYE product engines.

The catalog separates implemented foundations from planned capabilities so the UI
never advertises roadmap items as working features.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class EngineSpec:
    engine_id: str
    display_name: str
    implemented: tuple[str, ...]
    planned: tuple[str, ...]
    status: str

ENGINE_CATALOG: tuple[EngineSpec, ...] = (
    EngineSpec("sculpt", "Sculpt Engine",
        ("basic raise/lower/smooth brushes", "protect mask", "bounded snapshot undo/redo"),
        ("20+ sculpt brushes", "independent layers", "selection tools", "persistent unlimited history"),
        "foundation"),
    EngineSpec("ai", "AI Engine",
        ("MiDaS-small ONNX adapter interface; requires external model and onnxruntime"),
        ("semantic flower/leaf/face segmentation", "offline subject recognition", "detail-aware refinement"),
        "adapter-only"),
    EngineSpec("geometry", "Geometry Engine",
        ("closed 2.5D height-field mesh", "flat back and side walls", "structural mesh checks", "contain/tile fitting"),
        ("robust remesh", "subdivision", "LOD", "self-intersection repair", "full volumetric sculpt meshes"),
        "partial"),
    EngineSpec("material_render", "Material & Render Engine",
        ("basic Matplotlib height-grid preview"),
        ("marble/granite materials", "adjustable lights and shadows", "final renderer"),
        "planned"),
    EngineSpec("project", "Project Engine",
        ("basic .geye heightmap/mask/settings save and load"),
        ("layer stack persistence", "operation journal", "crash recovery", "versioned migrations"),
        "partial"),
    EngineSpec("cnc", "CNC Engine",
        ("millimetre-based geometry bounds and basic structural validation"),
        ("machine envelope", "tool library", "toolpath simulation", "collision checks", "controller postprocessors"),
        "planned"),
    EngineSpec("preview", "Preview Engine",
        ("interactive Matplotlib height-grid preview with rotate/zoom"),
        ("VTK viewport", "live sculpt updates", "measurement", "before/after comparison"),
        "partial"),
    EngineSpec("export", "Export Engine",
        ("validated STL export"),
        ("OBJ/PLY export", "CAM profiles", "export presets", "manufacturing report"),
        "partial"),
)

def get_engine_catalog() -> tuple[EngineSpec, ...]:
    return ENGINE_CATALOG

def get_engine_spec(engine_id: str) -> EngineSpec:
    for spec in ENGINE_CATALOG:
        if spec.engine_id == engine_id:
            return spec
    raise KeyError(f"Unknown engine: {engine_id}")
