import tempfile
import types
import unittest
from pathlib import Path

from services.road_survey_models import checked_file, resolve_model_path


class SurveyModelSelectionTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def weight(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test weight")
        return path.resolve()

    def test_legacy_config_still_resolves_system_model(self):
        expected = self.weight("static/datasets/5/train_results/weights/best.pt")
        self.assertEqual(resolve_model_path(5, {}, self.root), expected)

    def test_uploaded_and_existing_are_project_scoped(self):
        uploaded = self.weight("projects/7/uploaded_models/custom.pt")
        existing = self.weight("static/models/7/custom.pt")
        self.assertEqual(
            resolve_model_path(
                7, {"model_type": "uploaded", "uploaded_model": "custom.pt"}, self.root
            ),
            uploaded,
        )
        self.assertEqual(
            resolve_model_path(
                7, {"model_type": "existing", "existing_model": "custom.pt"}, self.root
            ),
            existing,
        )
        with self.assertRaises(ValueError):
            resolve_model_path(
                5, {"model_type": "uploaded", "uploaded_model": "custom.pt"}, self.root
            )

    def test_vision_config_resolves_saved_file_not_client_path(self):
        expected = self.weight("projects/yolo_base/custom.pt")
        record = types.SimpleNamespace(
            model_type="vision", model_path="projects/yolo_base/custom.pt"
        )
        self.assertEqual(
            resolve_model_path(
                7,
                {"model_type": "vision", "vision_config_id": 3},
                self.root,
                lambda key: record,
            ),
            expected,
        )
        record.model_type = "general"
        with self.assertRaises(ValueError):
            resolve_model_path(
                7,
                {"model_type": "vision", "vision_config_id": 3},
                self.root,
                lambda key: record,
            )

    def test_missing_deleted_and_traversal_models_fail_instead_of_fallback(self):
        self.weight("projects/7/uploaded_models/custom.pt")
        for filename in [
            "../custom.pt",
            "..\\custom.pt",
            "/tmp/custom.pt",
            "C:custom.pt",
            "missing.pt",
        ]:
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                checked_file(self.root / "projects/7/uploaded_models", filename)
        with self.assertRaises(ValueError):
            resolve_model_path(
                7,
                {"model_type": "vision", "vision_config_id": 3},
                self.root,
                lambda key: None,
            )

    def test_system_store_fallback_and_unknown_type(self):
        expected = self.weight("static/models/7/train/weights/best.pt")
        self.assertEqual(resolve_model_path(7, {}, self.root), expected)
        with self.assertRaises(ValueError):
            resolve_model_path(7, {"model_type": "arbitrary"}, self.root)

    def test_zero_byte_weights_are_rejected_before_loading(self):
        path = self.weight("projects/7/uploaded_models/empty.pt")
        path.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "为空"):
            resolve_model_path(
                7, {"model_type": "uploaded", "uploaded_model": "empty.pt"}, self.root
            )


if __name__ == "__main__":
    unittest.main()
