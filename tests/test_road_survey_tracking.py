import pickle
import unittest

import numpy as np

from services.road_survey_tracking import create_tracker, tracking_settings


class TrackingContinuityTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((200, 300, 3), dtype=np.uint8)

    def detection(self, confidence=0.95):
        return np.array([[80, 50, 140, 120, confidence, 0]], dtype=np.float32)

    def acquire(self, tracker):
        tracks = []
        for _ in range(4):
            tracks = tracker.update(self.detection(), self.image)
        self.assertEqual(len(tracks), 1)
        return int(tracks[0][4])

    def test_optimized_tracker_keeps_id_through_1_4_second_occlusion(self):
        for mode in ["legacy", "bytetrack", "botsort"]:
            with self.subTest(mode=mode):
                tracker = create_tracker({"tracking_mode": mode}, 25)
                old_id = self.acquire(tracker)
                for _ in range(35):
                    tracker.update(np.empty((0, 6), dtype=np.float32), self.image)
                tracks = []
                for _ in range(4):
                    tracks = tracker.update(self.detection(), self.image)
                new_id = int(tracks[0][4])
                self.assertEqual(new_id == old_id, mode != "legacy")

    def test_low_confidence_continues_existing_track_but_does_not_start_one(self):
        for mode in ["bytetrack", "botsort"]:
            with self.subTest(mode=mode):
                tracker = create_tracker({"tracking_mode": mode}, 25)
                for _ in range(4):
                    self.assertEqual(
                        len(tracker.update(self.detection(0.4), self.image)), 0
                    )
                identity = self.acquire(tracker)
                for _ in range(10):
                    tracks = tracker.update(self.detection(0.15), self.image)
                    self.assertEqual(int(tracks[0][4]), identity)

    def test_botsort_new_camera_does_not_reset_other_cameras_id_counter(self):
        first = create_tracker({"tracking_mode": "botsort"}, 25)
        identity = self.acquire(first)
        second = create_tracker({"tracking_mode": "botsort"}, 25)
        self.assertGreater(self.acquire(second), identity)
        restored = pickle.loads(pickle.dumps(first))
        tracks = restored.update(self.detection(), self.image)
        self.assertEqual(int(tracks[0][4]), identity)

    def test_invalid_settings_are_rejected_and_legacy_defaults_preserved(self):
        self.assertIsNone(tracking_settings({})["confidence"])
        self.assertEqual(tracking_settings({})["seconds"], 1)
        for seconds in [0, 11, True, float("nan"), "invalid"]:
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                tracking_settings(
                    {"tracking_mode": "bytetrack", "tracking_lost_seconds": seconds}
                )


if __name__ == "__main__":
    unittest.main()
