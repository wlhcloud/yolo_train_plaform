import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from werkzeug.datastructures import FileStorage

from services.model_uploads import save_model_upload


class ModelUploadTest(unittest.TestCase):
    def test_empty_upload_does_not_publish_or_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "best.pt"
            target.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "为空"):
                save_model_upload(
                    FileStorage(stream=io.BytesIO(b""), filename="best.pt"), target
                )
            self.assertEqual(target.read_bytes(), b"existing")
            self.assertEqual(len(list(Path(folder).iterdir())), 1)

    def test_truncated_torch_zip_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "best.pt"
            with self.assertRaisesRegex(ValueError, "不完整"):
                save_model_upload(
                    FileStorage(
                        stream=io.BytesIO(b"PK\x03\x04truncated"), filename="best.pt"
                    ),
                    target,
                )
            self.assertFalse(target.exists())

    def test_upload_rewinds_stream_and_reports_exact_size(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("model/data.pkl", b"fixture")
        expected = stream.getvalue()
        stream.seek(len(expected))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "best.pt"
            result = save_model_upload(
                FileStorage(stream=stream, filename="best.pt"), target
            )
            self.assertEqual(target.read_bytes(), expected)
            self.assertEqual(result["size_bytes"], len(expected))
            self.assertEqual(len(result["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
