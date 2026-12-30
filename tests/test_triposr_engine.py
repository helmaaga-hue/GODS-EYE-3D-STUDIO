import tempfile
import unittest
from pathlib import Path
import numpy as np
from engines.ai.triposr_engine import TripoSRONNXEngine, TripoSRUnavailable


class TripoSRContractTests(unittest.TestCase):
    def test_missing_models_are_reported_without_loading_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = TripoSRONNXEngine(folder)
            self.assertEqual(set(engine.missing_models()), set(engine.FILES.values()))

    def test_rgb_input_is_converted_to_rgba(self):
        arr = np.zeros((12, 20, 3), dtype=np.uint8)
        rgba = TripoSRONNXEngine._rgba(arr)
        self.assertEqual(rgba.shape, (12, 20, 4))
        self.assertTrue(np.all(rgba[:, :, 3] == 255))

    def test_grid_points_are_in_triposr_domain(self):
        points = TripoSRONNXEngine._points(0, 16, 4)
        self.assertEqual(points.shape, (16, 3))
        np.testing.assert_allclose(points.min(), -0.87, rtol=0.0, atol=1e-6)
        self.assertLessEqual(float(points.max()), 0.87 + 1e-6)

    def test_cloud_runner_can_use_four_cpu_threads(self):
        self.assertEqual(TripoSRONNXEngine("unused", threads=4).threads, 4)
        self.assertEqual(TripoSRONNXEngine("unused", threads=8).threads, 4)
        self.assertEqual(TripoSRONNXEngine("unused", threads=2).threads, 2)

    def test_resolution_is_guarded(self):
        engine = TripoSRONNXEngine("not-present")
        with self.assertRaises(ValueError):
            engine.reconstruct(np.zeros((8, 8, 3), dtype=np.uint8), resolution=256)

    def test_missing_model_raises_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = TripoSRONNXEngine(folder)
            with self.assertRaises(TripoSRUnavailable):
                engine._session("encoder")


if __name__ == "__main__":
    unittest.main()
