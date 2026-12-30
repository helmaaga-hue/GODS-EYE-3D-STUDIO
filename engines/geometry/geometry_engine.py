"""Manufacturing-aware 2.5D height-field mesh generation.

This converts a 2D height field into a closed relief mesh with a flat back.
It does not reconstruct arbitrary full-3D geometry.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import numpy as np
import trimesh


@dataclass(frozen=True)
class GeometryConfig:
    length_mm: float
    width_mm: float
    relief_height_mm: float = 20.0
    base_thickness_mm: float = 3.0
    max_resolution: int = 384
    fit_mode: Literal["contain", "tile"] = "contain"

    def validate(self) -> None:
        for name in ("length_mm", "width_mm", "relief_height_mm", "base_thickness_mm"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if not 16 <= self.max_resolution <= 512:
            raise ValueError("max_resolution must be between 16 and 512")
        if self.fit_mode not in ("contain", "tile"):
            raise ValueError("fit_mode must be 'contain' or 'tile'")


@dataclass
class MeshValidationReport:
    passed: bool
    watertight: bool
    winding_consistent: bool
    finite_coordinates: bool
    has_degenerate_faces: bool
    bounds_ok: bool
    flat_back_ok: bool
    volume_mm3: float
    face_count: int
    vertex_count: int
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class GeometryResult:
    mesh: trimesh.Trimesh
    height_field: np.ndarray
    config: GeometryConfig
    validation: MeshValidationReport
    notes: list[str] = field(default_factory=list)


def _resize_bilinear(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = image.shape
    if (in_h, in_w) == (out_h, out_w):
        return image.astype(np.float32, copy=True)
    ys, xs = np.linspace(0, in_h - 1, out_h), np.linspace(0, in_w - 1, out_w)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, in_h - 1), np.minimum(x0 + 1, in_w - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = image[y0[:, None], x0[None, :]] * (1 - wx) + image[y0[:, None], x1[None, :]] * wx
    bottom = image[y1[:, None], x0[None, :]] * (1 - wx) + image[y1[:, None], x1[None, :]] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


def _prepare_height_field(source: np.ndarray, config: GeometryConfig) -> tuple[np.ndarray, list[str]]:
    arr = np.asarray(source, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 2:
        raise ValueError("height_field must be a 2D array at least 2x2")
    if not np.isfinite(arr).all():
        raise ValueError("height_field contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
    target_ratio, source_ratio = config.length_mm / config.width_mm, arr.shape[1] / arr.shape[0]
    max_res, notes = config.max_resolution, []

    out_h = min(max_res, max(2, int(round(max_res / target_ratio))))
    out_w = min(max_res, max(2, int(round(out_h * target_ratio))))
    if config.fit_mode == "tile":
        best = min(
            ((abs(np.log(((cols / rows) * source_ratio) / target_ratio)), rows, cols)
             for rows in range(1, 17) for cols in range(1, 17)),
            key=lambda item: item[0],
        )
        _, rows, cols = best
        # Scale one tile to fit the chosen grid without changing its aspect ratio.
        tile_h = max(2, min(out_h // rows, int((out_w // cols) / source_ratio)))
        tile_w = max(2, int(round(tile_h * source_ratio)))
        if tile_w * cols > out_w:
            tile_w = max(2, out_w // cols)
            tile_h = max(2, int(round(tile_w / source_ratio)))
        tile = _resize_bilinear(arr, tile_h, tile_w)
        repeated = np.tile(tile, (rows, cols))
        canvas = np.zeros((out_h, out_w), dtype=np.float32)
        total_h, total_w = repeated.shape
        y0, x0 = (out_h - total_h) // 2, (out_w - total_w) // 2
        canvas[y0:y0 + total_h, x0:x0 + total_w] = repeated
        arr = canvas
        notes.append(f"Pattern repeated as {cols} column(s) x {rows} row(s); each motif keeps its aspect ratio.")
    else:
        canvas = np.zeros((out_h, out_w), dtype=np.float32)
        scale = min(out_w / arr.shape[1], out_h / arr.shape[0])
        fit_w, fit_h = max(2, int(round(arr.shape[1] * scale))), max(2, int(round(arr.shape[0] * scale)))
        fitted = _resize_bilinear(arr, fit_h, fit_w)
        y, x = (out_h - fit_h) // 2, (out_w - fit_w) // 2
        canvas[y:y + fit_h, x:x + fit_w] = fitted
        arr = canvas
        if abs(source_ratio - target_ratio) > 1e-3:
            notes.append("Contain mode preserves image proportions and pads unused area with zero relief.")
    if max(source.shape) > max_res:
        notes.append(f"Input resolution reduced to the {max_res}px geometry limit.")
    return np.clip(arr, 0.0, 1.0), notes


def build_relief_mesh(height_field: np.ndarray, config: GeometryConfig) -> trimesh.Trimesh:
    """Build a closed, flat-backed 2.5D mesh in millimetres."""
    config.validate()
    heights, _ = _prepare_height_field(height_field, config)
    rows, cols = heights.shape
    xx, yy = np.meshgrid(
        np.linspace(0.0, config.length_mm, cols, dtype=np.float32),
        np.linspace(0.0, config.width_mm, rows, dtype=np.float32),
    )
    top_z = config.base_thickness_mm + heights * config.relief_height_mm
    top = np.column_stack((xx.ravel(), yy.ravel(), top_z.ravel()))
    bottom = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(rows * cols, dtype=np.float32)))
    vertices, faces = np.vstack((top, bottom)).astype(np.float64), []
    offset = rows * cols

    def idx(r: int, c: int) -> int:
        return r * cols + c

    for r in range(rows - 1):
        for c in range(cols - 1):
            a, b, d, e = idx(r, c), idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1)
            faces.extend(((a, b, e), (a, e, d)))
            a, b, d, e = a + offset, b + offset, d + offset, e + offset
            faces.extend(((a, e, b), (a, d, e)))

    boundary = ([idx(0, c) for c in range(cols)] +
                [idx(r, cols - 1) for r in range(1, rows)] +
                [idx(rows - 1, c) for c in range(cols - 2, -1, -1)] +
                [idx(r, 0) for r in range(rows - 2, 0, -1)])
    for i, a in enumerate(boundary):
        b = boundary[(i + 1) % len(boundary)]
        ba, bb = a + offset, b + offset
        faces.extend(((a, ba, bb), (a, bb, b)))
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), process=False)


def validate_mesh(mesh: trimesh.Trimesh, config: GeometryConfig, tolerance: float = 1e-4) -> MeshValidationReport:
    """Structural validation only; self-intersection and CAM are not certified."""
    errors, warnings = [], []
    finite = bool(np.isfinite(mesh.vertices).all())
    watertight, winding = bool(mesh.is_watertight), bool(mesh.is_winding_consistent)
    degenerate = bool(len(mesh.faces) == 0 or np.any(mesh.area_faces <= tolerance * tolerance))
    if not finite: errors.append("Mesh contains non-finite vertex coordinates.")
    if not watertight: errors.append("Mesh is not watertight.")
    if not winding: errors.append("Face winding is inconsistent.")
    if degenerate: errors.append("Mesh contains empty or degenerate faces.")
    bounds_ok = flat_back_ok = False
    volume = float(mesh.volume) if finite and len(mesh.faces) else 0.0
    if finite and len(mesh.vertices):
        bounds = mesh.bounds
        bounds_ok = (
            abs(bounds[0, 0]) <= tolerance and abs(bounds[0, 1]) <= tolerance and
            abs(bounds[1, 0] - config.length_mm) <= tolerance and
            abs(bounds[1, 1] - config.width_mm) <= tolerance and
            abs(bounds[0, 2]) <= tolerance and
            bounds[1, 2] <= config.base_thickness_mm + config.relief_height_mm + tolerance and
            bounds[1, 2] >= config.base_thickness_mm - tolerance
        )
        if not bounds_ok: errors.append("Mesh bounds do not match requested dimensions.")
        flat_back_ok = bool(np.count_nonzero(np.abs(mesh.vertices[:, 2]) <= tolerance) >= 4)
        if not flat_back_ok: errors.append("Flat back at Z=0 could not be verified.")
    if volume <= 0: errors.append("Mesh volume is not positive; face orientation may be inverted.")
    warnings.append("Self-intersection, minimum cutter radius and CNC tool accessibility are not checked.")
    return MeshValidationReport(
        passed=not errors, watertight=watertight, winding_consistent=winding,
        finite_coordinates=finite, has_degenerate_faces=degenerate,
        bounds_ok=bounds_ok, flat_back_ok=flat_back_ok, volume_mm3=volume,
        face_count=len(mesh.faces), vertex_count=len(mesh.vertices),
        warnings=warnings, errors=errors,
    )


class GeometryEngine:
    engine_id = "geometry"
    display_name = "Geometry Engine"

    def build(self, height_field: np.ndarray, config: GeometryConfig) -> GeometryResult:
        config.validate()
        prepared, notes = _prepare_height_field(height_field, config)
        mesh = build_relief_mesh(prepared, config)
        return GeometryResult(mesh, prepared, config, validate_mesh(mesh, config), notes)

    def build_from_mesh(self, source_mesh: trimesh.Trimesh, config: GeometryConfig) -> GeometryResult:
        """Project an AI full-3D mesh into a closed, flat-backed CNC relief."""
        from .mesh_relief import mesh_to_height_field
        height_field, projection_notes = mesh_to_height_field(
            source_mesh, config, resolution=config.max_resolution
        )
        result = self.build(height_field, config)
        result.notes.extend(projection_notes)
        return result

    def export_stl(self, result: GeometryResult, path: str | Path) -> Path:
        if not result.validation.passed:
            raise ValueError("STL export blocked: geometry validation failed.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        result.mesh.export(target, file_type="stl")
        return target
