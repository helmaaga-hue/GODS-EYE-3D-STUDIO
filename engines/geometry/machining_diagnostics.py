"""Advisory surface diagnostics for CNC preparation; not CAM validation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SurfaceDiagnostics:
    sample_pitch_x_mm: float
    sample_pitch_y_mm: float
    max_slope_deg: float
    percentile95_slope_deg: float
    max_neighbor_step_mm: float
    relief_range_mm: float
    sample_count: int
    notes: tuple[str, ...]


def analyze_surface(height_field: np.ndarray, length_mm: float, width_mm: float,
                    relief_height_mm: float) -> SurfaceDiagnostics:
    """Measure height-field sampling and gradients in physical millimetres."""
    h = np.asarray(height_field, dtype=np.float64)
    if h.ndim != 2 or min(h.shape) < 2:
        raise ValueError("height_field must be a 2D array at least 2x2")
    if not np.isfinite(h).all():
        raise ValueError("height_field contains non-finite values")
    if not all(np.isfinite(v) and v > 0 for v in
               (length_mm, width_mm, relief_height_mm)):
        raise ValueError("physical dimensions and relief height must be positive and finite")

    rows, cols = h.shape
    dx = float(length_mm) / (cols - 1)
    dy = float(width_mm) / (rows - 1)
    z = (h - float(h.min())) / max(float(h.max() - h.min()), 1e-12)
    z *= float(relief_height_mm)
    dz_dy, dz_dx = np.gradient(z, dy, dx, edge_order=1)
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    step_x = float(np.max(np.abs(np.diff(z, axis=1)))) if cols > 1 else 0.0
    step_y = float(np.max(np.abs(np.diff(z, axis=0)))) if rows > 1 else 0.0
    notes = [
        "این گزارش فقط شیب و تراکم نمونه‌برداری سطح را اندازه می‌گیرد.",
        "قطر ابزار، شعاع گوشه، جنس سنگ، سرعت برش و دسترسی ابزار بررسی نشده‌اند.",
        "برای تأیید مسیر ابزار و جلوگیری از برخورد، شبیه‌سازی CAM با مشخصات دستگاه لازم است.",
    ]
    if max(dx, dy) > 1.0:
        notes.append("فاصله نمونه‌برداری از ۱ میلی‌متر بیشتر است؛ جزئیات ریز ممکن است در مش ثبت نشوند.")
    if float(np.max(slope)) > 45.0:
        notes.append("بخش‌هایی با شیب بیش از ۴۵ درجه وجود دارد؛ قابلیت پرداخت آن به ابزار و روش ماشین‌کاری وابسته است.")
    return SurfaceDiagnostics(
        sample_pitch_x_mm=dx,
        sample_pitch_y_mm=dy,
        max_slope_deg=float(np.max(slope)),
        percentile95_slope_deg=float(np.percentile(slope, 95)),
        max_neighbor_step_mm=max(step_x, step_y),
        relief_range_mm=float(np.max(z) - np.min(z)),
        sample_count=int(h.size),
        notes=tuple(notes),
    )
