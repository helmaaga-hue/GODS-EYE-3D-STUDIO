import os
import unittest
from unittest.mock import patch
import numpy as np
import trimesh

from engines.ai.meshy_cloud_engine import MeshyCloudEngine, MeshyCloudError


class MeshyCloudAdapterTests(unittest.TestCase):
    def test_api_key_is_required_but_not_loaded_from_project_files(self):
        with patch.dict(os.environ, {"MESHY_API_KEY": ""}, clear=False):
            with self.assertRaises(MeshyCloudError):
                MeshyCloudEngine("")

    def test_rgb_array_becomes_supported_data_uri(self):
        source = np.zeros((32, 48, 3), dtype=np.uint8)
        uri = MeshyCloudEngine._image_data_uri(source)
        self.assertTrue(uri.startswith("data:image/png;base64,"))
        self.assertGreater(len(uri), 100)

    def test_glb_round_trip_returns_finite_triangle_mesh(self):
        source = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
        glb = source.export(file_type="glb")
        mesh = MeshyCloudEngine._mesh_from_glb(glb)
        self.assertGreater(len(mesh.vertices), 4)
        self.assertGreater(len(mesh.faces), 4)
        self.assertEqual(mesh.faces.shape[1], 3)
        self.assertTrue(np.isfinite(mesh.vertices).all())

    def test_missing_image_path_is_reported(self):
        with self.assertRaises(MeshyCloudError):
            MeshyCloudEngine._image_data_uri("not-a-real-image.png")


if __name__ == "__main__":
    unittest.main()
