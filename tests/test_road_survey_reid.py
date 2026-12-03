import pickle
import unittest
from unittest.mock import patch

import numpy as np

from services.road_survey_checkpoint import checkpoint_tracker, restore_tracker_runtime
from services.road_survey_reid import VehicleReID
from services.road_survey_tracking import create_tracker, tracking_settings


class FakeEncoder:
    def get_features(self, boxes, image):
        return np.ones((len(boxes), 512), dtype=np.float32) / np.sqrt(512)

    def __getstate__(self):
        raise TypeError("GPU encoders must not be serialized in frame checkpoints")


class VehicleReIDTest(unittest.TestCase):
    def test_encoder_is_used_and_restored_without_putting_runtime_in_checkpoint(self):
        spec = {"sha256": "test-sha", "bytes": 123, "mtime_ns": 1}
        with (
            patch("services.road_survey_reid.reid_spec", return_value=spec),
            patch("services.road_survey_reid.VehicleReID", side_effect=FakeEncoder),
        ):
            config = {"tracking_mode": "botsort_reid"}
            tracker = create_tracker(config, 25)
            self.assertTrue(tracker.with_reid)
            image = np.zeros((100, 100, 3), dtype=np.uint8)
            boxes = np.array([[10, 10, 40, 60, 0.95, 0]], dtype=np.float32)
            for _ in range(3):
                tracks = tracker.update(boxes, image)
            identity = int(tracks[0][4])
            original_encoder = tracker.model
            snapshot = pickle.loads(pickle.dumps(checkpoint_tracker(tracker)))
            self.assertIsNone(snapshot.model)
            self.assertIs(tracker.model, original_encoder)
            fresh = create_tracker(config, 25)
            restored = restore_tracker_runtime(snapshot, fresh)
            self.assertIs(restored.model, fresh.model)
            self.assertEqual(int(restored.update(boxes, image)[0][4]), identity)

    def test_weight_identity_participates_in_settings(self):
        spec = {"sha256": "first", "bytes": 123, "mtime_ns": 1}
        with patch("services.road_survey_reid.reid_spec", return_value=spec):
            first = tracking_settings({"tracking_mode": "botsort_reid"})
            spec["sha256"] = "second"
            second = tracking_settings({"tracking_mode": "botsort_reid"})
        self.assertNotEqual(first["reid_identity"], second["reid_identity"])
        self.assertEqual(first["kind"], "botsort")

    def test_memory_retry_is_internal_to_encoder_and_keeps_crop_count(self):
        calls = []

        class Session:
            def run(self, output, inputs):
                batch = inputs["input"]
                calls.append(len(batch))
                if len(batch) > 2:
                    raise RuntimeError("CUDA out of memory")
                features = np.ones((len(batch), 512), dtype=np.float32)
                features[:, 0] = batch[:, 0, 0, 0]
                return [features]

        encoder = object.__new__(VehicleReID)
        encoder.session = Session()
        encoder.input_name = "input"
        encoder.batch_size = 4
        encoder.mean = np.zeros((3, 1, 1), dtype=np.float32)
        encoder.std = np.ones((3, 1, 1), dtype=np.float32)
        image = np.zeros((30, 90, 3), dtype=np.uint8)
        image[:, :30] = 30
        image[:, 30:60] = 90
        image[:, 60:] = 180
        boxes = np.array([[0, 0, 30, 30], [30, 0, 60, 30], [60, 0, 90, 30]])
        result = encoder.get_features(boxes, image)
        self.assertEqual(result.shape, (3, 512))
        self.assertEqual(calls, [3, 1, 1, 1])
        self.assertTrue(np.all(np.diff(result[:, 0]) > 0))
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5)
        self.assertEqual(encoder.get_features([], image).shape, (0, 512))


if __name__ == "__main__":
    unittest.main()
