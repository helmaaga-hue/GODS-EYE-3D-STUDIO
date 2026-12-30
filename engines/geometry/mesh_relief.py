"""Project TripoSR triangle geometry into a CNC relief height field.

Each projected mesh triangle contributes its interpolated top-facing height.
Overlapping front/back triangles keep the maximum Z value. Pixels outside the
projected triangle silhouette remain flat, preserving gaps between petals and
other concave details better than a convex-hull point-cloud interpolation.
"""
from __future__ import annotations

import numpy as np
import trimesh

from .geometry_engine import GeometryConfig


def mesh_to_height_field(
    mesh: trimesh.Trimesh,
    config: GeometryConfig,
    resolution: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Rasterize the actual AI mesh triangles into a normalized single-sided relief."""
    config.validate()
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        raise ValueError("AI mesh is empty or is not a triangular 3D mesh.")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("AI mesh contains invalid vertex coordinates.")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("AI mesh triangle indices are invalid.")
    bounds = mesh.bounds
    extent = bounds[1] - bounds[0]
    if not np.isfinite(extent).all() or min(float(extent[0]), float(extent[1]), float(extent[2])) <= 1e-8:
        raise ValueError("AI mesh must have non-zero X, Y and Z dimensions.")

    side = int(resolution or config.max_resolution)
    if not 16 <= side <= 512:
        raise ValueError("projection resolution must be between 16 and 512.")
    rows = min(side, max(16, int(round(side * config.width_mm / config.length_mm))))
    cols = min(side, max(16, int(round(side * config.length_mm / config.width_mm))))

    # Fit the object in XY without independently stretching its proportions.
    fit = min(config.length_mm / float(extent[0]), config.width_mm / float(extent[1]))
    xy = (vertices[:, :2] - (bounds[0, :2] + bounds[1, :2]) / 2.0) * fit
    xy[:, 0] += config.length_mm / 2.0
    xy[:, 1] += config.width_mm / 2.0
    pixel_xy = np.empty_like(xy)
    pixel_xy[:, 0] = xy[:, 0] * (cols - 1) / config.length_mm
    pixel_xy[:, 1] = xy[:, 1] * (rows - 1) / config.width_mm

    z = vertices[:, 2]
    z_low, z_high = float(z.min()), float(z.max())
    if z_high - z_low <= 1e-8:
        raise ValueError("AI mesh has no measurable relief height.")
    z_norm = np.clip((z - z_low) / (z_high - z_low), 0.0, 1.0)

    try:
        from skimage.draw import polygon
    except ImportError as exc:
        raise RuntimeError("Mesh-to-relief rasterization requires scikit-image; install requirements-ai.txt.") from exc

    height = np.zeros((rows, cols), dtype=np.float32)
    # Rasterize face-by-face. The model's projected concavities and gaps are
    # retained; intersecting front/back triangles use the highest surface.
    for face in faces:
        tri = pixel_xy[face]
        z_tri = z_norm[face]
        x1, y1 = tri[0]
        x2, y2 = tri[1]
        x3, y3 = tri[2]
        denominator = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if abs(float(denominator)) <= 1e-10:
            continue
        rr, cc = polygon(tri[:, 1], tri[:, 0], shape=(rows, cols))
        if len(rr) == 0:
            continue
        px, py = cc.astype(np.float64), rr.astype(np.float64)
        w1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / denominator
        w2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / denominator
        w3 = 1.0 - w1 - w2
        values = np.clip(w1 * z_tri[0] + w2 * z_tri[1] + w3 * z_tri[2], 0.0, 1.0)
        height[rr, cc] = np.maximum(height[rr, cc], values.astype(np.float32))

    if float(height.max() - height.min()) < 1e-4:
        raise ValueError("AI mesh triangle projection produced no usable relief surface.")
    notes = [
        "RELIEF CNC was generated from the actual TripoSR mesh triangles, not from image brightness.",
        "Triangle rasterization preserves projected mesh silhouette and concave gaps; overlapping surfaces keep the highest Z.",
        "XY proportions are preserved and areas outside the mesh projection remain flat.",
        "This is a single-sided top projection; hidden/back geometry is not reproduced in the relief.",
        "Cutter accessibility, minimum thickness, self-intersections and CAM still require separate validation.",
    ]
    return height, notes
