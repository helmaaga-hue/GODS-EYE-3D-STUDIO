"""Pluggable offline single-image-to-3D engine.

No generative model is bundled here. A backend must be installed locally,
registered explicitly, and must write a real mesh artifact before success.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from .contracts import ReconstructionArtifact, ReconstructionRequest, SubjectKind
from .runtime_policy import OfflineRuntimeProfile


class ReconstructionBackend(ABC):
    backend_id: str
    supported_subjects: tuple[SubjectKind, ...]

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return local readiness and a human-readable reason."""
        raise NotImplementedError

    @abstractmethod
    def reconstruct(self, request: ReconstructionRequest,
                    output_dir: Path) -> ReconstructionArtifact:
        """Run local inference and write a mesh artifact."""
        raise NotImplementedError


class OfflineAIEngine:
    engine_id = "ai"
    display_name = "GOD'S EYE Offline AI Engine"

    def __init__(self, profile: OfflineRuntimeProfile | None = None):
        self.profile = profile or OfflineRuntimeProfile.for_legacy_windows()
        self._backends: dict[str, ReconstructionBackend] = {}

    def register_backend(self, backend: ReconstructionBackend) -> None:
        backend_id = getattr(backend, "backend_id", "")
        if not backend_id or backend_id in self._backends:
            raise ValueError(f"Invalid or duplicate reconstruction backend: {backend_id!r}")
        self._backends[backend_id] = backend

    def backend_status(self) -> dict[str, tuple[bool, str]]:
        return {key: backend.is_available() for key, backend in self._backends.items()}

    def reconstruct(self, backend_id: str, request: ReconstructionRequest,
                    output_dir: str | Path) -> ReconstructionArtifact:
        request.validate()
        if request.device != self.profile.device:
            raise ValueError("Request device does not match the configured offline profile")
        if request.max_image_side > self.profile.max_image_side:
            raise ValueError(
                f"Image limit for this workstation profile is {self.profile.max_image_side}px"
            )
        try:
            backend = self._backends[backend_id]
        except KeyError as exc:
            raise RuntimeError(f"No local 3D reconstruction backend is registered: {backend_id}") from exc
        if request.subject not in backend.supported_subjects and SubjectKind.UNKNOWN not in backend.supported_subjects:
            raise ValueError(f"Backend '{backend_id}' does not support subject '{request.subject.value}'")
        ready, reason = backend.is_available()
        if not ready:
            raise RuntimeError(f"Backend '{backend_id}' is not ready: {reason}")
        target = Path(output_dir).resolve()
        target.mkdir(parents=True, exist_ok=True)
        artifact = backend.reconstruct(request, target)
        artifact.validate()
        if artifact.backend_id != backend_id:
            raise RuntimeError("Backend returned an artifact with a mismatched backend id")
        return artifact
