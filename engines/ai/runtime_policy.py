"""Conservative CPU-first runtime limits for older Windows workstations."""
from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True, slots=True)
class OfflineRuntimeProfile:
    device: str = "cpu"
    cpu_threads: int = 2
    max_image_side: int = 512
    max_concurrent_models: int = 1
    safe_mode: bool = True

    def __post_init__(self) -> None:
        if self.device != "cpu":
            raise ValueError("The initial GOD'S EYE offline profile is CPU-only")
        if not 1 <= self.cpu_threads <= max(1, os.cpu_count() or 1):
            raise ValueError("cpu_threads exceeds the available logical CPU count")
        if not 64 <= self.max_image_side <= 2048:
            raise ValueError("max_image_side must be between 64 and 2048")
        if self.max_concurrent_models != 1:
            raise ValueError("The low-memory profile allows one loaded AI model at a time")

    @classmethod
    def for_legacy_windows(cls) -> "OfflineRuntimeProfile":
        logical = max(1, os.cpu_count() or 1)
        return cls(cpu_threads=min(2, logical), max_image_side=512)

    def warnings(self, *, required_ram_gb: float | None = None,
                 available_ram_gb: float | None = None) -> tuple[str, ...]:
        notes = [
            "CPU-only inference is enabled; large 3D models may be very slow.",
            "Only one AI model should be loaded at a time on the low-memory profile.",
            "Generated geometry must be reviewed and validated before CNC use.",
        ]
        if required_ram_gb is not None and available_ram_gb is not None:
            if required_ram_gb > available_ram_gb:
                notes.append("Estimated model memory exceeds currently available RAM.")
        elif required_ram_gb is not None:
            notes.append("Available RAM could not be measured; model loading is not guaranteed.")
        return tuple(notes)
