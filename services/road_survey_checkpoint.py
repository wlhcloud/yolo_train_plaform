"""Atomic, local-only inference snapshots paired with an audit byte offset."""

import copy
import hashlib
import json
import os
import pickle
import threading
from pathlib import Path

_id_lock = threading.Lock()


def checkpoint_tracker(tracker):
    if getattr(tracker, "_road_reid_enabled", False):
        snapshot = copy.copy(tracker)
        snapshot.model = None
        return snapshot
    return tracker


def restore_tracker_runtime(snapshot, fresh):
    if getattr(snapshot, "_road_reid_enabled", False):
        if not getattr(fresh, "_road_reid_enabled", False):
            raise ValueError("断点中的车辆ReID设置与当前不一致，请重新运行")
        snapshot.model = fresh.model
    return snapshot


def compact_retired_tracks(tracker):
    """ByteTrack only needs removed IDs still awaiting removal from lost_stracks.

    Older retired tracks cannot be associated again, but the upstream tracker keeps
    them forever. Keeping their histories makes every frame and snapshot slower.
    Preserve the intersection until the next update consumes it; active/lost track
    state and stream-wide counting deduplication are untouched.
    """
    if hasattr(tracker, "removed_stracks") and hasattr(tracker, "lost_stracks"):
        pending = {track.id for track in tracker.lost_stracks}
        tracker.removed_stracks = [
            track for track in tracker.removed_stracks if track.id in pending
        ]


def track_base(kind="bytetrack"):
    if kind == "botsort":
        from boxmot.trackers.botsort.basetrack import BaseTrack
    else:
        from boxmot.trackers.bytetrack.basetrack import BaseTrack
    return BaseTrack


def track_id_highwater(kind="bytetrack"):
    return track_base(kind)._count


def reserve_track_ids(minimum=0, kind="bytetrack"):
    BaseTrack = track_base(kind)

    with _id_lock:
        if not getattr(BaseTrack, "_road_ids_locked", False):

            def next_id():
                with _id_lock:
                    BaseTrack._count += 1
                    return BaseTrack._count

            BaseTrack.next_id = staticmethod(next_id)
            # BoT-SORT constructors otherwise reset IDs belonging to other cameras.
            BaseTrack.clear_count = staticmethod(lambda: None)
            BaseTrack._road_ids_locked = True
        BaseTrack._count = max(BaseTrack._count, minimum)


def signature(config, stream, source, model):
    weight = getattr(model, "ckpt_path", None)
    identity = None
    if weight and Path(weight).is_file():
        stat = Path(weight).stat()
        identity = [str(Path(weight).resolve()), stat.st_size, stat.st_mtime_ns]
    from services.road_survey_tracking import tracking_settings

    settings = tracking_settings(config)
    value = [1, config, stream, source, model.names, identity]
    if settings["mode"] != "legacy":
        value = [2, settings, *value]
    regions = [source.get("regions", {})] + [
        segment.get("regions", {}) for segment in source.get("region_segments", [])
    ]
    if any(r.get("mode") == "line" for group in regions for r in group.values()):
        value = ["directed-line-v2", *value]
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


class StreamCheckpoint:
    def __init__(self, path, fingerprint):
        self.path = Path(path)
        self.fingerprint = fingerprint

    def load(self):
        if not self.path.exists():
            return None
        # Only read the application's own snapshot, never an uploaded checkpoint.
        try:
            with self.path.open("rb") as handle:
                state = pickle.load(handle)
        except Exception as error:
            raise ValueError(
                "帧断点读取失败，请使用重新运行，避免遗漏或重复计数"
            ) from error
        if state.get("signature") != self.fingerprint:
            return None
        return state

    def save(self, state, audit):
        audit.flush()
        os.fsync(audit.fileno())
        state = {**state, "signature": self.fingerprint, "audit_offset": audit.tell()}
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)
