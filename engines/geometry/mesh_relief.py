"""Project a reconstructed full 3D mesh into a CNC relief height field.

The projection keeps the highest visible surface along +Z, fits the XY
footprint inside the requested stock while preserving aspect ratio, and
leaves the area outside the projected convex hull at zero relief.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.interpolate import griddata
from scipy.spatial import QhullError

from .geometry_engine import GeometryConfig


def mesh_to_height_field(
    mesh: trimesh.Trimesh,
    config: GeometryConfig,
    resolution: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Convert a validated 3D mesh projection to a normalized 2D relief field."""
    config.validate()
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        raise ValueError("AI mesh is empty or is not a triangular 3D mesh.")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("AI mesh contains invalid vertex coordinates.")
    bounds = mesh.bounds
    extent = bounds[1] - bounds[0]
    if not np.isfinite(extent).all() or min(float(extent[0]), float(extent[1]), float(extent[2])) <= 1e-8:
        raise ValueError("AI mesh must have non-zero X, Y and Z dimensions.")

    side = int(resolution or config.max_resolution)
    if not 16 <= side <= 512:
        raise ValueError("projection resolution must be between 16 and 512.")
    rows = min(side, max(16, int(round(side * config.width_mm / config.length_mm))))
    cols = min(side, max(16, int(round(side * config.length_mm / config.width_mm))))

    # Preserve the reconstructed object's XY proportions; do not stretch it
    # independently to the stock dimensions.
    fit = min(config.length_mm / float(extent[0]), config.width_mm / float(extent[1]))
    xy = (vertices[:, :2] - (bounds[0, :2] + bounds[1, :2]) / 2.0) * fit
    xy[:, 0] += config.length_mm / 2.0
    xy[:, 1] += config.width_mm / 2.0
    z = vertices[:, 2]
    z_low, z_high = float(z.min()), float(z.max())
    if z_high - z_low <= 1e-8:
        raise ValueError("AI mesh has no measurable relief height.")
    z_norm = np.clip((z - z_low) / (z_high - z_low), 0.0, 1.0)

    # Multiple front/back vertices can share the same projected XY coordinate.
    # Keep the highest surface sample for a top-down CNC relief.
    unique_xy, inverse = np.unique(np.round(xy, decimals=7), axis=0, return_inverse=True)
    unique_z = np.full(len(unique_xy), -np.inf, dtype=np.float64)
    np.maximum.at(unique_z, inverse, z_norm)
    if len(unique_xy) < 3:
        raise ValueError("AI mesh does not contain enough distinct projected points.")

    gx = np.linspace(0.0, config.length_mm, cols, dtype=np.float64)
    gy = np.linspace(0.0, config.width_mm, rows, dtype=np.float64)
    xx, yy = np.meshgrid(gx, gy)
    query = np.column_stack((xx.ravel(), yy.ravel()))
    try:
        projected = griddata(unique_xy, unique_z, query, method="linear")
    except QhullError as exc:
        raise ValueError("AI mesh projection is degenerate; repair or regenerate the 3D mesh.") from exc
    projected = np.asarray(projected, dtype=np.float32).reshape(rows, cols)
    # Points outside the projected mesh hull become the flat stock background.
    projected[~np.isfinite(projected)] = 0.0
    projected = np.clip(projected, 0.0, 1.0)
    if float(projected.max() - projected.min()) < 1e-4:
        raise ValueError("AI mesh projection produced no usable height variation.")

    notes = [
        "RELIEF CNC was generated from the TripoSR mesh, not from image brightness.",
        "Projection uses the highest surface along +Z; hidden/back geometry is not represented in a single-sided relief.",
        "XY proportions are preserved and unused stock area remains flat.",
        "The result still requires cutter-accessibility, minimum-thickness and CAM validation before machining.",
    ]
    return projected, notes
