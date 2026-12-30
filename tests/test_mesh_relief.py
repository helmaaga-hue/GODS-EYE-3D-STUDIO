import unittest
import numpy as np
import trimesh

from engines.geometry.geometry_engine import GeometryConfig, GeometryEngine
from engines.geometry.mesh_relief import mesh_to_height_field


class MeshReliefTests(unittest.TestCase):
    def setUp(self):
        self.config = GeometryConfig(
            length_mm=120.0,
            width_mm=80.0,
            relief_height_mm=18.0,
            base_thickness_mm=6.0,
            max_resolution=64,
        )
        self.source = trimesh.creation.icosphere(subdivisions=2, radius=1.0)

    def test_ai_mesh_projects_to_non_flat_height_field(self):
        height, notes = mesh_to_height_field(self.source, self.config, resolution=64)
        self.assertEqual(height.ndim, 2)
        self.assertTrue(np.isfinite(height).all())
        self.assertGreater(float(height.max()), 0.5)
        self.assertGreater(float(height.max() - height.min()), 0.25)
        self.assertTrue(any("TripoSR" in note for note in notes))

    def test_geometry_engine_builds_closed_flat_backed_relief_from_ai_mesh(self):
        result = GeometryEngine().build_from_mesh(self.source, self.config)
        self.assertTrue(result.validation.passed, result.validation.errors)
        self.assertTrue(result.mesh.is_watertight)
        self.assertAlmostEqual(float(result.mesh.bounds[0, 2]), 0.0, places=5)
        self.assertAlmostEqual(float(result.mesh.bounds[1, 2]), 24.0, places=3)
        self.assertGreater(float(result.height_field.max() - result.height_field.min()), 0.25)


if __name__ == "__main__":
    unittest.main()
