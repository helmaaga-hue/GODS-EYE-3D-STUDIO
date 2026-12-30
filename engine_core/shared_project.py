"""Versioned shared project state passed between GOD'S EYE engines."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np

@dataclass
class SharedProjectState:
    project_id: str
    length_mm: float
    width_mm: float
    relief_height_mm: float
    base_thickness_mm: float
    source_rgb: np.ndarray | None = None
    height_field: np.ndarray | None = None
    proposed_height_field: np.ndarray | None = None
    proposal_revision: int = -1
    mask: np.ndarray | None = None
    mesh: Any = None
    ai_mesh: Any = None
    validation: Any = None
    material: str = "marble"
    metadata: dict[str, Any] = field(default_factory=dict)
    revision: int = 0
    geometry_revision: int = -1
    preview_revision: int = -1
    export_revision: int = -1

    def __post_init__(self) -> None:
        for name in ("length_mm", "width_mm", "relief_height_mm", "base_thickness_mm"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, value)

    def set_source_image(self, image: np.ndarray) -> None:
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3 or min(arr.shape[:2]) < 2:
            raise ValueError("source image must be an RGB array at least 2x2")
        if not np.isfinite(arr).all():
            raise ValueError("source image contains non-finite values")
        self.source_rgb = np.asarray(np.clip(arr, 0, 255), dtype=np.uint8).copy()
        self.proposed_height_field = None
        self.proposal_revision = -1
        self.ai_mesh = None
        self.metadata["geometry_source"] = "image_heightfield"

    def set_ai_mesh(self, mesh: Any) -> None:
        if mesh is None or not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
            raise ValueError("AI mesh must provide vertices and triangular faces")
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
            raise ValueError("AI mesh vertices are invalid")
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4:
            raise ValueError("AI mesh faces are invalid")
        if not np.isfinite(vertices).all():
            raise ValueError("AI mesh contains non-finite coordinates")
        self.ai_mesh = mesh.copy()
        self.revision += 1
        self.mesh = None
        self.validation = None
        self.geometry_revision = -1
        self.preview_revision = -1
        self.export_revision = -1
        self.metadata["geometry_source"] = "triposr_mesh"

    def set_ai_proposal(self, height_field: np.ndarray) -> None:
        arr = np.asarray(height_field, dtype=np.float32)
        if arr.ndim != 2 or min(arr.shape) < 2 or not np.isfinite(arr).all():
            raise ValueError("AI proposal must be a finite 2D array at least 2x2")
        self.proposed_height_field = arr.copy()
        self.proposal_revision = self.revision

    def discard_ai_proposal(self) -> None:
        self.proposed_height_field = None
        self.proposal_revision = -1

    def update_height_field(self, height_field: np.ndarray, *, origin: str = "unknown") -> int:
        arr = np.asarray(height_field, dtype=np.float32)
        if arr.ndim != 2 or min(arr.shape) < 2 or not np.isfinite(arr).all():
            raise ValueError("height_field must be a finite 2D array at least 2x2")
        self.height_field = arr.copy()
        self.revision += 1
        self.mesh = None
        self.validation = None
        self.geometry_revision = -1
        self.preview_revision = -1
        self.export_revision = -1
        self.ai_mesh = None
        self.metadata["geometry_source"] = "sculpt_heightfield"
        self.metadata["last_height_change_origin"] = origin
        return self.revision

    def mark_geometry_built(self, mesh: Any, validation: Any) -> None:
        self.mesh, self.validation = mesh, validation
        self.geometry_revision = self.revision
        self.preview_revision = -1
        self.export_revision = -1

    def mark_previewed(self) -> None:
        if self.geometry_revision != self.revision:
            raise RuntimeError("Cannot preview stale geometry")
        self.preview_revision = self.revision

    def authorize_export(self) -> None:
        if self.geometry_revision != self.revision:
            raise RuntimeError("Cannot export: geometry is missing or stale")
        if self.validation is None or not bool(getattr(self.validation, "passed", False)):
            raise RuntimeError("Cannot export: geometry validation has not passed")
        self.export_revision = self.revision
