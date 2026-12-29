import unittest
from engine_core.product_engine_catalog import ENGINE_CATALOG, get_engine_spec

class EngineCatalogTests(unittest.TestCase):
    def test_all_eight_engines_are_registered_once(self):
        ids = [item.engine_id for item in ENGINE_CATALOG]
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(ids)), 8)

    def test_catalog_does_not_claim_roadmap_features_as_implemented(self):
        sculpt = get_engine_spec("sculpt")
        self.assertIn("basic raise/lower/smooth brushes", sculpt.implemented)
        self.assertIn("20+ sculpt brushes", sculpt.planned)
        self.assertNotIn("20+ sculpt brushes", sculpt.implemented)

    def test_unknown_engine_raises(self):
        with self.assertRaises(KeyError):
            get_engine_spec("unknown")

if __name__ == "__main__":
    unittest.main()
