import unittest
import numpy as np
from engines.geometry.photo_depth import MidasSmallOnnxEstimator, guided_refine_depth


class FakeInput:
    name = "image"


class FakeSession:
    def get_inputs(self):
        return [FakeInput()]

    def run(self, _outputs, feed):
        tensor = next(iter(feed.values()))
        self.input_shape = tensor.shape
        y, x = np.mgrid[0:256, 0:256]
        return [((x + y).astype(np.float32))[None, None, :, :]]


class PhotoDepthTests(unittest.TestCase):
    def test_estimator_preserves_landscape_source_shape(self):
        estimator = MidasSmallOnnxEstimator("unused.onnx", refine_edges=False)
        fake = FakeSession()
        estimator._session = fake
        result = estimator.estimate(np.zeros((120, 180, 3), dtype=np.uint8))
        self.assertEqual(fake.input_shape, (1, 3, 256, 256))
        self.assertEqual(result.shape, (120, 180))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(result.max()), float(result.min()))

    def test_estimator_preserves_portrait_source_shape(self):
        estimator = MidasSmallOnnxEstimator("unused.onnx", refine_edges=False)
        estimator._session = FakeSession()
        result = estimator.estimate(np.zeros((180, 90, 3), dtype=np.uint8))
        self.assertEqual(result.shape, (180, 90))

    def test_guided_refinement_returns_finite_normalized_depth(self):
        rgb = np.zeros((32, 48, 3), dtype=np.uint8)
        rgb[:, 24:] = 255
        depth = np.tile(np.linspace(0, 1, 48, dtype=np.float32), (32, 1))
        refined = guided_refine_depth(rgb, depth)
        self.assertEqual(refined.shape, depth.shape)
        self.assertTrue(np.isfinite(refined).all())
        self.assertGreaterEqual(float(refined.min()), 0.0)
        self.assertLessEqual(float(refined.max()), 1.0)

    def test_invalid_input_rejected(self):
        estimator = MidasSmallOnnxEstimator("unused.onnx")
        estimator._session = FakeSession()
        with self.assertRaises(ValueError):
            estimator.estimate(np.zeros((10, 10), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
