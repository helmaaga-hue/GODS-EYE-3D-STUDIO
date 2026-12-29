"""Typed contracts shared by offline image-to-3D AI backends."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class SubjectKind(str, Enum):
    FLOWER = "flower"
    FOLIAGE = "foliage"
    FACE = "face"
    SCULPTURE = "sculpture"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ReconstructionRequest:
    """A local-only reconstruction request; dimensions are not inferred here."""
    image_path: Path
    subject: SubjectKind = SubjectKind.UNKNOWN
    max_image_side: int = 512
    device: str = "cpu"
    options: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.image_path, Path):
            raise TypeError("image_path must be a pathlib.Path")
        if not self.image_path.is_file():
            raise FileNotFoundError(f"Input image does not exist: {self.image_path}")
        if self.max_image_side < 64 or self.max_image_side > 2048:
            raise ValueError("max_image_side must be between 64 and 2048")
        if self.device != "cpu":
            raise ValueError("This offline profile currently permits CPU inference only")


@dataclass(frozen=True, slots=True)
class ReconstructionArtifact:
    """Backend-produced artifact; the engine does not claim it is CNC-ready."""
    output_path: Path
    format: str
    backend_id: str
    warnings: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.output_path.is_file():
            raise FileNotFoundError("Reconstruction backend did not create its output file")
        if self.format.lower() not in {"glb", "gltf", "obj", "ply", "stl"}:
            raise ValueError(f"Unsupported reconstruction format: {self.format}")
