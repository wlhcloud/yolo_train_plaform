"""Versioned tracker presets shared by formal surveys and review playback."""

import math
from pathlib import Path

import numpy as np


def tracking_settings(config):
    mode = config.get("tracking_mode", "legacy")
    if mode not in {"legacy", "bytetrack", "botsort", "botsort_reid"}:
        raise ValueError("请选择有效的追踪方式")
    if mode == "legacy":
        return {"mode": mode, "kind": "bytetrack", "seconds": 1.0, "confidence": None}
    seconds = config.get("tracking_lost_seconds", 3)
    if isinstance(seconds, bool):
        raise ValueError("丢失保留时间须为1至10秒")  # noqa: TRY004 -- config errors return HTTP 400
    try:
        seconds = float(seconds)
    except (ValueError, TypeError) as error:
        raise ValueError("丢失保留时间须为1至10秒") from error
    if not math.isfinite(seconds) or not 1 <= seconds <= 10:
        raise ValueError("丢失保留时间须为1至10秒")
    result = {
        "mode": mode,
        "kind": "botsort" if mode == "botsort_reid" else mode,
        "seconds": seconds,
        "confidence": 0.1,
    }
    if mode == "botsort_reid":
        from services.road_survey_reid import reid_spec

        spec = reid_spec()
        result["reid_identity"] = [spec["sha256"], spec["bytes"], spec["mtime_ns"]]
    return result


class FixedCameraMotion:
    """Region segments describe fixed cameras; do not estimate motion from traffic."""

    def apply(self, image, detections=None):
        return np.eye(2, 3, dtype=np.float32)


def create_tracker(config, fps):
    from services.road_survey_checkpoint import reserve_track_ids

    settings = tracking_settings(config)
    if settings["mode"] != "legacy":
        reserve_track_ids(kind=settings["kind"])
    fps = max(1, round(float(fps)))
    # BoxMOT scales its buffer against 30fps. The UI specifies recording seconds.
    buffer = round(settings["seconds"] * 30)
    if settings["kind"] == "bytetrack":
        from boxmot import ByteTrack

        tracker = ByteTrack(
            min_conf=0.1,
            track_thresh=0.5,
            track_buffer=buffer,
            match_thresh=0.8,
            frame_rate=fps,
        )
    else:
        import torch
        from boxmot import BotSort

        tracker = BotSort(
            reid_weights=Path("unused.pt"),
            device=torch.device("cpu"),
            half=False,
            with_reid=False,
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.5,
            track_buffer=buffer,
            match_thresh=0.8,
            frame_rate=fps,
            cmc_method="ecc",
        )
        tracker.cmc = FixedCameraMotion()
        if settings["mode"] == "botsort_reid":
            from services.road_survey_reid import VehicleReID

            tracker.model = VehicleReID()
            tracker.with_reid = True
            tracker._road_reid_enabled = True
    tracker._road_tracker_kind = settings["kind"]
    return tracker
