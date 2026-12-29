import tempfile
import unittest
from pathlib import Path
import numpy as np
from engines.ai.triposr_engine import TripoSROnxxEngine, TripoSRUnavailable


class TripoSRContractTests(unittest.TestCase):
    def test_missing_models_are_reported_without_loading_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = TripoSROnxxEngine(folder)
            self.assertEqual(set(engine.missing_models()), set(engine.FILES.values()))

    def test_rgb_input_is_converted_to_rgba(self):
        arr = np.zeros((12, 20, 3), dtype=np.uint8)
        rgba = TripoSROnxxEngine._rgba(arr)
        self.assertEqual(rgba.shape, (12, 20, 4))
        self.assertTrue(np.all(rgba[:, :, 3] == 255))

    def test_grid_points_are_in_triposr_domain(self):
        points = TripoSROnxxEngine._points(0, 16, 4)
        self.assertEqual(points.shape, (16, 3))
        self.assertAlmostEqual(float(points.min()), -0.87, places=5)
        self.assertLessEqual(float(points.max()), 0.87)

    def test_resolution_is_guarded(self):
        engine = TripoSROnxxEngine("not-present")
        with self.assertRaises(ValueError):
            engine.reconstruct(np.zeros((8, 8, 3), dtype=np.uint8), resolution=256)

    def test_missing_model_raises_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = TripoSROnxxEngine(folder)
            with self.assertRaises(TripoSRUnavailable):
                engine._session("encoder")


if __name__ == "__main__":
    unittest.main()
