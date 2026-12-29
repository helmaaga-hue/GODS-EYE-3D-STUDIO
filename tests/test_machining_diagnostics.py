import unittest
import numpy as np
from engines.geometry import analyze_surface


class MachiningDiagnosticsTests(unittest.TestCase):
    def test_flat_surface_has_zero_slope_and_step(self):
        report = analyze_surface(np.zeros((10, 20)), 190, 90, 15)
        self.assertAlmostEqual(report.max_slope_deg, 0.0, places=6)
        self.assertAlmostEqual(report.max_neighbor_step_mm, 0.0, places=6)
        self.assertAlmostEqual(report.sample_pitch_x_mm, 10.0, places=6)
        self.assertAlmostEqual(report.sample_pitch_y_mm, 10.0, places=6)

    def test_reports_steep_surface(self):
        h = np.tile(np.linspace(0, 1, 20), (10, 1))
        report = analyze_surface(h, 19, 9, 20)
        self.assertGreater(report.max_slope_deg, 45.0)
        self.assertTrue(any("۴۵" in note for note in report.notes))

    def test_rejects_non_finite_data(self):
        h = np.zeros((4, 4))
        h[1, 1] = np.nan
        with self.assertRaises(ValueError):
            analyze_surface(h, 100, 50, 10)

    def test_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            analyze_surface(np.zeros((4, 4)), 0, 50, 10)


if __name__ == "__main__":
    unittest.main()
