import unittest
import numpy as np
from engines.geometry import enhance_height_field


class HeightFieldEnhancementTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[0:48, 0:64]
        self.image = np.clip(0.5 + 0.22 * np.sin(x / 5) * np.cos(y / 7), 0, 1).astype(np.float32)

    def test_output_is_finite_and_normalized(self):
        result = enhance_height_field(self.image)
        self.assertEqual(result.shape, self.image.shape)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_gamma_changes_depth_profile(self):
        low = enhance_height_field(self.image, gamma=0.7)
        high = enhance_height_field(self.image, gamma=2.0)
        self.assertGreater(float(np.mean(np.abs(low - high))), 0.01)

    def test_invert_reverses_relief(self):
        normal = enhance_height_field(self.image, smoothing=0, detail=0)
        inverted = enhance_height_field(self.image, smoothing=0, detail=0, invert=True)
        np.testing.assert_allclose(normal + inverted, 1.0, atol=1e-5)

    def test_nan_is_rejected(self):
        bad = self.image.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            enhance_height_field(bad)

    def test_invalid_controls_are_rejected(self):
        with self.assertRaises(ValueError):
            enhance_height_field(self.image, gamma=9.0)


if __name__ == "__main__":
    unittest.main()
