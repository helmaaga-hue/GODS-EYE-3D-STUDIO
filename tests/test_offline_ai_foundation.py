import tempfile
import unittest
from pathlib import Path

from engines.ai import (
    ModelRegistry, ModelSpec, ModelUnavailableError,
    OfflineAIEngine, OfflineRuntimeProfile,
    ReconstructionArtifact, ReconstructionRequest, ReconstructionBackend,
    SubjectKind,
)


class FakeBackend(ReconstructionBackend):
    backend_id = "fake-cpu"
    supported_subjects = (SubjectKind.FLOWER, SubjectKind.FACE, SubjectKind.SCULPTURE)

    def __init__(self, ready=True):
        self.ready = ready

    def is_available(self):
        return self.ready, "test backend"

    def reconstruct(self, request, output_dir):
        output = output_dir / "test.obj"
        output.write_text("# test mesh placeholder\n", encoding="utf-8")
        return ReconstructionArtifact(output, "obj", self.backend_id)


class OfflineAIFoundationTests(unittest.TestCase):
    def test_registry_reports_missing_local_weights_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ModelRegistry(tmp)
            registry.register(ModelSpec(
                "depth-test", "Test depth model", ("depth",),
                ("depth/test.onnx",), license_name="test"
            ))
            status = registry.inspect("depth-test")
            self.assertFalse(status.available)
            self.assertEqual(len(status.missing_files), 1)
            with self.assertRaises(ModelUnavailableError):
                registry.require("depth-test")

    def test_registry_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = ModelRegistry(tmp)
            with self.assertRaises(ValueError):
                registry.register(ModelSpec("bad", "Bad", ("3d",), ("../escape.ckpt",)))

    def test_cpu_profile_is_conservative(self):
        profile = OfflineRuntimeProfile.for_legacy_windows()
        self.assertEqual(profile.device, "cpu")
        self.assertLessEqual(profile.cpu_threads, 2)
        self.assertEqual(profile.max_concurrent_models, 1)
        self.assertTrue(profile.warnings())

    def test_reconstruction_requires_registered_ready_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "input.png"
            image.write_bytes(b"placeholder")
            request = ReconstructionRequest(image, SubjectKind.FLOWER)
            engine = OfflineAIEngine()
            with self.assertRaises(RuntimeError):
                engine.reconstruct("missing", request, root / "out")
            engine.register_backend(FakeBackend(ready=False))
            with self.assertRaises(RuntimeError):
                engine.reconstruct("fake-cpu", request, root / "out")

    def test_backend_artifact_must_exist_and_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "input.png"
            image.write_bytes(b"placeholder")
            engine = OfflineAIEngine()
            engine.register_backend(FakeBackend())
            result = engine.reconstruct(
                "fake-cpu", ReconstructionRequest(image, SubjectKind.FLOWER), root / "out"
            )
            self.assertTrue(result.output_path.is_file())
            self.assertEqual(result.format, "obj")

    def test_legacy_profile_rejects_oversized_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "input.png"
            image.write_bytes(b"placeholder")
            engine = OfflineAIEngine(OfflineRuntimeProfile.for_legacy_windows())
            engine.register_backend(FakeBackend())
            request = ReconstructionRequest(image, SubjectKind.FACE, max_image_side=1024)
            with self.assertRaises(ValueError):
                engine.reconstruct("fake-cpu", request, root / "out")


if __name__ == "__main__":
    unittest.main()
