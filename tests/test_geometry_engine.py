import unittest
import numpy as np
from engines.geometry import GeometryConfig, GeometryEngine, build_relief_mesh, validate_mesh


class GeometryEngineTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[0:32, 0:48]
        self.height = (np.sin(x / 5) * np.cos(y / 6) + 1) / 2
        self.config = GeometryConfig(180, 60, 12, 3, 96)

    def test_mesh_is_closed_and_flat_backed(self):
        report = validate_mesh(build_relief_mesh(self.height, self.config), self.config)
        self.assertTrue(report.watertight, report.errors)
        self.assertTrue(report.flat_back_ok, report.errors)
        self.assertTrue(report.passed, report.errors)

    def test_dimensions_are_millimetres(self):
        bounds = build_relief_mesh(self.height, self.config).bounds
        self.assertAlmostEqual(bounds[1, 0], 180, places=4)
        self.assertAlmostEqual(bounds[1, 1], 60, places=4)
        self.assertAlmostEqual(bounds[0, 2], 0, places=4)

    def test_tile_mode_reports_repetition(self):
        result = GeometryEngine().build(self.height, GeometryConfig(180, 60, max_resolution=96, fit_mode="tile"))
        self.assertTrue(any("repeated" in note for note in result.notes))

    def test_nan_input_is_rejected(self):
        bad = self.height.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            build_relief_mesh(bad, self.config)

    def test_resolution_limit_is_enforced(self):
        with self.assertRaises(ValueError):
            GeometryConfig(100, 50, max_resolution=900).validate()


if __name__ == "__main__":
    unittest.main()
