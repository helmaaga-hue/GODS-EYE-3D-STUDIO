"""Local model registry. Discovery is filesystem-only; no implicit network use."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    display_name: str
    tasks: tuple[str, ...]
    required_files: tuple[str, ...]
    license_name: str = "Unverified - review before distribution"
    source_url: str = ""
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelStatus:
    model_id: str
    available: bool
    present_files: tuple[Path, ...]
    missing_files: tuple[Path, ...]
    license_name: str
    notes: tuple[str, ...] = ()


class ModelUnavailableError(RuntimeError):
    pass


class ModelRegistry:
    """Resolves explicitly installed model files under one project model folder."""

    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root).resolve()
        self.model_root = (self.project_root / "models").resolve()
        self._specs: dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec) -> None:
        if not spec.model_id or spec.model_id in self._specs:
            raise ValueError(f"Invalid or duplicate model id: {spec.model_id!r}")
        if not spec.required_files:
            raise ValueError("A model must declare at least one required file")
        for item in spec.required_files:
            candidate = Path(item)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ValueError("Model file paths must stay inside the models directory")
        self._specs[spec.model_id] = spec

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._specs[model_id]
        except KeyError as exc:
            raise KeyError(f"Unknown local model: {model_id}") from exc

    def inspect(self, model_id: str) -> ModelStatus:
        spec = self.get(model_id)
        paths = tuple((self.model_root / item).resolve() for item in spec.required_files)
        if any(self.model_root not in path.parents for path in paths):
            raise ValueError("Resolved model path escaped the models directory")
        present = tuple(path for path in paths if path.is_file())
        missing = tuple(path for path in paths if not path.is_file())
        return ModelStatus(
            model_id=spec.model_id,
            available=not missing,
            present_files=present,
            missing_files=missing,
            license_name=spec.license_name,
            notes=spec.notes,
        )

    def require(self, model_id: str) -> tuple[Path, ...]:
        status = self.inspect(model_id)
        if not status.available:
            missing = ", ".join(str(path) for path in status.missing_files)
            raise ModelUnavailableError(f"Model '{model_id}' is incomplete. Missing: {missing}")
        return status.present_files

    def list_status(self) -> tuple[ModelStatus, ...]:
        return tuple(self.inspect(model_id) for model_id in sorted(self._specs))
