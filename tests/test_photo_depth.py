import unittest
import numpy as np
from engines.geometry.photo_depth import MidasSmallOnnxEstimator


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
    def test_estimator_preprocesses_rgb_and_resizes_depth_back(self):
        estimator = MidasSmallOnnxEstimator("unused.onnx")
        fake = FakeSession()
        estimator._session = fake
        rgb = np.zeros((120, 180, 3), dtype=np.uint8)
        result = estimator.estimate(rgb)
        self.assertEqual(fake.input_shape, (1, 3, 256, 256))
        self.assertEqual(result.shape, (120, 180))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(result.max()), float(result.min()))

    def test_invalid_input_rejected(self):
        estimator = MidasSmallOnnxEstimator("unused.onnx")
        estimator._session = FakeSession()
        with self.assertRaises(ValueError):
            estimator.estimate(np.zeros((10, 10), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
