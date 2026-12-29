"""GOD'S EYE geometry engine."""
from .geometry_engine import GeometryConfig, GeometryEngine, GeometryResult, MeshValidationReport, build_relief_mesh, validate_mesh
from .heightfield import enhance_height_field
from .photo_depth import MidasSmallOnnxEstimator, DepthModelUnavailable
from .machining_diagnostics import SurfaceDiagnostics, analyze_surface

__all__ = ["GeometryConfig", "GeometryEngine", "GeometryResult", "MeshValidationReport", "build_relief_mesh", "validate_mesh", "enhance_height_field", "MidasSmallOnnxEstimator", "DepthModelUnavailable", "SurfaceDiagnostics", "analyze_surface"]
