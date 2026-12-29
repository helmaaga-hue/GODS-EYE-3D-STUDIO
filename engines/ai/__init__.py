"""Offline AI engine foundation for GOD'S EYE.

The package defines model discovery, CPU resource policy and pluggable
single-image reconstruction backends. It never downloads weights or calls a
cloud service implicitly.
"""
from .contracts import ReconstructionRequest, ReconstructionArtifact, SubjectKind
from .model_registry import ModelRegistry, ModelSpec, ModelStatus, ModelUnavailableError
from .runtime_policy import OfflineRuntimeProfile
from .reconstruction_engine import OfflineAIEngine, ReconstructionBackend
from .triposr_engine import TripoSROnxxEngine, TripoSRResult, TripoSRUnavailable

__all__ = [
    "ReconstructionRequest", "ReconstructionArtifact", "SubjectKind",
    "ModelRegistry", "ModelSpec", "ModelStatus", "ModelUnavailableError",
    "OfflineRuntimeProfile", "OfflineAIEngine", "ReconstructionBackend",
    "TripoSROnxxEngine", "TripoSRResult", "TripoSRUnavailable",
]
