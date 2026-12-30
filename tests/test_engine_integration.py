import unittest
import numpy as np
import trimesh
from engine_core.shared_project import SharedProjectState
from engine_core.integration import EngineCoordinator

class FakeValidation:
    passed = True

class EngineIntegrationTests(unittest.TestCase):
    def make_coordinator(self):
        p = SharedProjectState("test", 100, 50, 10, 3)
        return p, EngineCoordinator(p)

    def test_all_eight_engines_have_dependency_nodes(self):
        p, c = self.make_coordinator()
        self.assertEqual(len(c.nodes), 8)
        self.assertEqual(set(c.health_report()), set(c.nodes))

    def test_ai_mesh_flows_through_coordinator_into_geometry(self):
        p, c = self.make_coordinator()
        c.set_ai_mesh(trimesh.creation.icosphere(subdivisions=2, radius=1.0))
        self.assertEqual(p.metadata["geometry_source"], "triposr_mesh")
        result = c.build_geometry(max_resolution=64, fit_mode="contain")
        self.assertTrue(result.validation.passed, result.validation.errors)
        self.assertIsNotNone(p.mesh)
        self.assertEqual(p.geometry_revision, p.revision)
        self.assertTrue(any("TripoSR" in note for note in result.notes))

    def test_source_image_is_shared_as_validated_rgb(self):
        p, c = self.make_coordinator()
        source = np.zeros((8, 10, 3), dtype=np.uint8)
        c.set_source_image(source)
        self.assertEqual(p.source_rgb.shape, (8, 10, 3))
        self.assertEqual(p.source_rgb.dtype, np.uint8)

    def test_ai_proposal_does_not_overwrite_sculpt_data_until_approved(self):
        p, c = self.make_coordinator()
        original = np.ones((4, 4), dtype=np.float32) * .25
        c.update_height_field(original, origin="sculpt")
        c.propose_ai_height(np.ones((4, 4), dtype=np.float32) * .8)
        np.testing.assert_array_equal(p.height_field, original)
        c.apply_ai_proposal()
        np.testing.assert_array_equal(p.height_field, np.ones((4, 4), dtype=np.float32) * .8)
        self.assertIsNone(p.proposed_height_field)

    def test_stale_ai_proposal_cannot_replace_newer_sculpt_data(self):
        p, c = self.make_coordinator()
        c.update_height_field(np.full((4, 4), .2), origin="sculpt")
        c.propose_ai_height(np.full((4, 4), .8))
        c.update_height_field(np.full((4, 4), .4), origin="sculpt")
        with self.assertRaises(RuntimeError):
            c.apply_ai_proposal()
        np.testing.assert_array_equal(p.height_field, np.full((4, 4), .4, dtype=np.float32))

    def test_height_change_invalidates_downstream_products(self):
        p, c = self.make_coordinator()
        p.mesh, p.validation = object(), FakeValidation()
        p.geometry_revision = p.revision
        p.preview_revision = p.revision
        p.export_revision = p.revision
        c.update_height_field(np.zeros((4, 4), dtype=np.float32), origin="sculpt")
        self.assertIsNone(p.mesh)
        self.assertEqual(p.geometry_revision, -1)
        self.assertEqual(p.preview_revision, -1)
        self.assertEqual(p.export_revision, -1)

    def test_stale_geometry_cannot_be_previewed_or_exported(self):
        p, c = self.make_coordinator()
        with self.assertRaises(RuntimeError):
            p.mark_previewed()
        with self.assertRaises(RuntimeError):
            c.require_export_approval()

    def test_invalid_height_field_is_rejected(self):
        p, c = self.make_coordinator()
        with self.assertRaises(ValueError):
            c.update_height_field(np.array([[np.nan, 0], [1, 0]], dtype=np.float32))

if __name__ == "__main__":
    unittest.main()
