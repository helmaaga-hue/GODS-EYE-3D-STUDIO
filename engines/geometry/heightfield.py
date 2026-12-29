"""Image-to-depth shaping helpers. These are deterministic controls, not AI depth estimation."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def enhance_height_field(
    source: np.ndarray,
    gamma: float = 1.35,
    detail: float = 0.25,
    smoothing: float = 0.6,
    invert: bool = False,
) -> np.ndarray:
    """Convert grayscale values into a smoother, detail-preserving normalized relief field.

    Percentile normalization limits the influence of isolated highlights/shadows.
    Gamma controls depth distribution; unsharp detail restores local features after
    denoising. This does not infer semantic/object depth from a photograph.
    """
    arr = np.asarray(source, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 2:
        raise ValueError("source must be a 2D array at least 2x2")
    if not np.isfinite(arr).all():
        raise ValueError("source contains NaN or infinite values")
    if not 0.25 <= float(gamma) <= 3.0:
        raise ValueError("gamma must be between 0.25 and 3.0")
    if not 0.0 <= float(detail) <= 1.0:
        raise ValueError("detail must be between 0.0 and 1.0")
    if not 0.0 <= float(smoothing) <= 3.0:
        raise ValueError("smoothing must be between 0.0 and 3.0")

    lo, hi = np.percentile(arr, (1.0, 99.0))
    if hi <= lo + 1e-8:
        normalized = np.zeros_like(arr)
    else:
        normalized = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    if smoothing > 0:
        softened = gaussian_filter(normalized, sigma=float(smoothing), mode="nearest")
    else:
        softened = normalized

    if detail > 0:
        high_frequency = normalized - gaussian_filter(normalized, sigma=1.2, mode="nearest")
        shaped = softened + high_frequency * float(detail)
    else:
        shaped = softened

    shaped = np.clip(shaped, 0.0, 1.0)
    shaped = np.power(shaped, float(gamma), dtype=np.float32)
    if invert:
        shaped = 1.0 - shaped
    return np.ascontiguousarray(np.clip(shaped, 0.0, 1.0), dtype=np.float32)
