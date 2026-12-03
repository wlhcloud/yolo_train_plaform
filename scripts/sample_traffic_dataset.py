"""Extract an unlabelled, video-grouped traffic seed dataset from survey manifests.

Reads the application's HTTP API and local videos; never modifies survey jobs.
Run on the machine that owns the mounted videos. Class hints are NOT annotations.
"""

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import random
import shutil
import subprocess
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

QUOTAS = {5: 200, 7: 180, 10: 160, 12: 140, 9: 120, 8: 100, 11: 100}
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
PRIORITIES = [
    "电动自行车",
    "普通自行车",
    "出租车",
    "单机公交车",
    "铰接公交车",
    "大货车",
    "小货车",
    "大客车非公交",
    "中巴车",
    "作业车",
    "外卖电动自行车",
    "电动三轮车",
    "快递货运三轮车",
    "摩托车",
]
CLASSES = [
    "小客车",
    "出租车",
    "单机公交车",
    "铰接公交车",
    "大货车",
    "小货车",
    "大客车非公交",
    "摩托车",
    "电动自行车",
    "普通自行车",
    "外卖电动自行车",
    "电动三轮车",
    "快递货运三轮车",
    "中巴车",
    "作业车",
]


def allocate(total, weights):
    raw = {key: total * value / sum(weights.values()) for key, value in weights.items()}
    result = {key: int(value) for key, value in raw.items()}
    order = sorted(weights, key=lambda key: raw[key] - result[key], reverse=True)
    for key in order[: total - sum(result.values())]:
        result[key] += 1
    return result


def light_bin(second):
    hour = (second / 3600) % 24
    if 7 <= hour < 10 or 17 <= hour < 19:
        return "peak"
    if 5 <= hour < 7 or 16 <= hour < 17 or 19 <= hour < 20:
        return "transition"
    return "day" if 10 <= hour < 16 else "night"


def group_files(files, rng):
    strata = collections.defaultdict(list)
    for index, item in enumerate(files):
        strata[
            (
                item["width"],
                item["height"],
                light_bin((item["start"] + item["end"]) / 2),
            )
        ].append(index)
    groups = {split: [] for split in SPLITS}
    for indices in strata.values():
        rng.shuffle(indices)
        counts = allocate(len(indices), SPLITS)
        at = 0
        for split, count in counts.items():
            groups[split].extend(indices[at : at + count])
            at += count
    # A short three-hour camera can have only a few clips per stratum.
    for split in SPLITS:
        if not groups[split]:
            donor = max(groups, key=lambda key: len(groups[key]))
            if len(groups[donor]) < 2:
                raise ValueError("Not enough distinct videos for independent splits")
            groups[split].append(groups[donor].pop())
    return groups


def hints_for_task(task):
    hints = collections.defaultdict(lambda: collections.defaultdict(list))
    completed = (task.get("result") or {}).get("completed", {})
    for key, result in completed.items():
        path = Path(result["audit_path"])
        if not path.is_file():
            continue
        seen = set()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                event = json.loads(line)
                label = event.get("class_name")
                if label not in PRIORITIES:
                    continue
                identity = (event["file"], label, int(event["second"] // 30))
                if identity in seen:
                    continue
                seen.add(identity)
                hints[key][label].append((event["file"], float(event["second"])))
    return hints


def candidates(task, camera, indices, stage, hints, rng):
    files = camera["files"]
    allowed = {files[index]["path"]: index for index in indices}
    if stage == "targeted":
        pools = {}
        for label in PRIORITIES:
            values = [
                (allowed[path], second, label)
                for path, second in hints.get(camera["key"], {}).get(label, [])
                if path in allowed
            ]
            rng.shuffle(values)
            pools[label] = values
        while any(pools.values()):
            for values in pools.values():
                if values:
                    index, second, label = values.pop()
                    item = files[index]
                    # Avoid the clip's unstable first/last GOP.
                    second = min(item["end"] - 3, max(item["start"] + 3, second + 0.4))
                    yield index, second, label
    # Core coverage, and fallback when the old detector has no useful hints.
    # Round-robin strata avoids selecting only bright daytime clips.
    strata = collections.defaultdict(list)
    for index in indices:
        item = files[index]
        strata[
            (
                item["width"],
                item["height"],
                light_bin((item["start"] + item["end"]) / 2),
            )
        ].append(index)
    for values in strata.values():
        rng.shuffle(values)
    bins = list(strata.values())
    for turn in range(40):
        for position in range(max(map(len, bins))):
            for values in bins:
                if position < len(values):
                    index = values[position]
                    item = files[index]
                    low, high = (
                        max(3, item["duration"] * 0.08),
                        min(item["duration"] - 3, item["duration"] * 0.92),
                    )
                    if high <= low:
                        continue
                    yield index, item["start"] + rng.uniform(low, high), None


def decode(item, second):
    offset = second - item["start"]
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{offset:.6f}",
        "-threads",
        "1",
        "-i",
        item["path"],
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-frames:v",
        "1",
        "-c:v",
        "mjpeg",
        "-q:v",
        "2",
        "-threads",
        "1",
        "-f",
        "image2pipe",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, timeout=45, check=False)
    if result.returncode or not result.stdout:
        raise ValueError(
            "Frame decode failed: " + result.stderr.decode(errors="replace")[-300:]
        )
    image = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (item["height"], item["width"]):
        raise ValueError("Decoded image dimensions do not match source metadata")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    edges = cv2.resize(
        gray,
        (
            min(960, gray.shape[1]),
            round(gray.shape[0] * min(960, gray.shape[1]) / gray.shape[1]),
        ),
    )
    sharpness, mean = float(cv2.Laplacian(edges, cv2.CV_64F).var()), float(gray.mean())
    if sharpness < 8 or mean < 5 or mean > 245:
        raise ValueError(
            f"Very low information frame: sharpness={sharpness:.2f}, mean={mean:.2f}"
        )

    def dhash(part):
        reduced = cv2.resize(part, (9, 8), interpolation=cv2.INTER_AREA)
        return int.from_bytes(
            np.packbits(reduced[:, 1:] > reduced[:, :-1]).tobytes(), "big"
        )

    return (
        result.stdout,
        small,
        dhash(gray),
        dhash(gray[gray.shape[0] // 2 :]),
        sharpness,
        mean,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--api", default="http://127.0.0.1:5555/api/project/5/road-surveys"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--total", type=int, default=1000)
    parser.add_argument("--extend-from", type=Path)
    parser.add_argument(
        "--road-quotas", help="JSON object mapping task IDs to final image counts"
    )
    args = parser.parse_args()
    quotas = (
        {int(k): int(v) for k, v in json.loads(args.road_quotas).items()}
        if args.road_quotas
        else allocate(args.total, QUOTAS)
    )
    if set(quotas) != set(QUOTAS) or sum(quotas.values()) != args.total:
        raise ValueError("Road quotas must cover the seven roads and sum to total")
    existing = []
    if args.extend_from:
        existing = [
            json.loads(line)
            for line in (args.extend_from / "manifest.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
    cv2.setNumThreads(1)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(
            "Use a new output directory; existing datasets are never overwritten"
        )
    output.mkdir(parents=True)
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True)
    tasks = []
    if args.extend_from:
        tasks = json.loads(
            (args.extend_from / "survey-snapshots.json").read_text(encoding="utf-8")
        )
        previous_groups = {
            g["path"]: g["split"]
            for g in json.loads(
                (args.extend_from / "video-groups.json").read_text(encoding="utf-8")
            )
        }
        for task in tasks:
            for camera in task["manifest"]["streams"]:
                camera["sample_splits"] = {split: [] for split in SPLITS}
                for index, item in enumerate(camera["files"]):
                    camera["sample_splits"][previous_groups[item["path"]]].append(index)
    else:
        for task_id in quotas:
            with urllib.request.urlopen(
                args.api + "/" + str(task_id), timeout=30
            ) as response:
                tasks.append(json.load(response)["task"])
    (output / "survey-snapshots.json").write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rng = random.Random(args.seed)
    slots, source_groups = [], []
    for task in tasks:
        cameras = task["manifest"]["streams"]
        hints = hints_for_task(task) if quotas[task["id"]] > 100 else {}
        weights = {
            c["key"]: (
                4
                if task["id"] == 5 and c["key"] == "1:1"
                else 3
                if task["id"] == 5
                else 1
            )
            for c in cameras
        }
        for camera in cameras:
            if not args.extend_from:
                camera["sample_splits"] = group_files(camera["files"], rng)
            for split, indices in camera["sample_splits"].items():
                for index in indices:
                    item = camera["files"][index]
                    stat = Path(item["path"]).stat()
                    if (
                        stat.st_size != item["size"]
                        or stat.st_mtime_ns != item["mtime_ns"]
                    ):
                        raise ValueError(
                            "Source video changed; rescan before sampling: "
                            + item["path"]
                        )
                    source_groups.append(
                        {
                            "task_id": task["id"],
                            "camera": camera["key"],
                            "split": split,
                            "path": item["path"],
                        }
                    )
        previous_targeted = sum(
            r["road_id"] == task["id"] and r["stage"] == "targeted" for r in existing
        )
        coverage_budget = min(
            round(args.total * 0.7 / len(tasks)), quotas[task["id"]] - previous_targeted
        )
        for split, proportion in SPLITS.items():
            for stage, budget in [
                ("coverage", round(coverage_budget * proportion)),
                (
                    "targeted",
                    round((quotas[task["id"]] - coverage_budget) * proportion),
                ),
            ]:
                for camera in cameras:
                    count = allocate(budget, weights)[camera["key"]]
                    count -= sum(
                        r["road_id"] == task["id"]
                        and r["camera"] == camera["key"]
                        and r["split"] == split
                        and r["stage"] == stage
                        for r in existing
                    )
                    if count < 0:
                        raise ValueError(
                            "Existing per-camera allocation exceeds requested quota"
                        )
                    if count:
                        slots.append(
                            {
                                "task": task,
                                "camera": camera,
                                "split": split,
                                "stage": stage,
                                "remaining": count,
                                "min_gap": 45
                                if camera["files"][-1]["end"]
                                - camera["files"][0]["start"]
                                < 5 * 3600
                                else 90,
                                "generator": candidates(
                                    task,
                                    camera,
                                    camera["sample_splits"][split],
                                    stage,
                                    hints,
                                    rng,
                                ),
                            }
                        )
    assert len({g["path"] for g in source_groups}) == len(source_groups), (
        "A source file appears in multiple splits"
    )
    (output / "video-groups.json").write_text(
        json.dumps(source_groups, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    accepted, rejected, signatures = [], collections.Counter(), []
    used_times = collections.defaultdict(list)
    started = time.monotonic()
    manifest = (output / "manifest.jsonl").open("w", encoding="utf-8")
    errors = (output / "rejections.jsonl").open("w", encoding="utf-8")
    for record in existing:
        source = args.extend_from / record["image"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != record["image_sha256"]:
            raise ValueError("Existing image checksum mismatch")
        destination = output / record["image"]
        shutil.copy2(source, destination)
        image = cv2.imread(str(source))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        reduced = cv2.resize(
            gray[gray.shape[0] // 2 :], (9, 8), interpolation=cv2.INTER_AREA
        )
        lower = int.from_bytes(
            np.packbits(reduced[:, 1:] > reduced[:, :-1]).tobytes(), "big"
        )
        signatures.append(
            (
                int(record["dhash"], 16),
                lower,
                cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(
                    np.int16
                ),
            )
        )
        used_times[(record["road_id"], record["camera"])].append(
            record["survey_second"]
        )
        accepted.append(record)
        manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest.flush()
    print(f"REUSED {len(existing)}; TARGET {args.total}", flush=True)

    def prepare(slot):
        for _ in range(50000):
            try:
                index, second, hint = next(slot["generator"])
            except StopIteration:
                # Random proposals can miss narrow remaining time windows.
                # Fill the widest admissible interval without reducing the gap.
                key = (slot["task"]["id"], slot["camera"]["key"])
                intervals = []
                gap = slot["min_gap"]
                for candidate_index in slot["camera"]["sample_splits"][slot["split"]]:
                    candidate_file = slot["camera"]["files"][candidate_index]
                    free = [(candidate_file["start"] + 3, candidate_file["end"] - 3)]
                    for old in sorted(used_times[key]):
                        remaining = []
                        for low, high in free:
                            if old + gap <= low or old - gap >= high:
                                remaining.append((low, high))
                            else:
                                if low < old - gap:
                                    remaining.append((low, old - gap))
                                if old + gap < high:
                                    remaining.append((old + gap, high))
                        free = remaining
                    intervals.extend(
                        (high - low, candidate_index, (low + high) / 2)
                        for low, high in free
                        if high > low
                    )
                if not intervals:
                    raise RuntimeError(
                        f"No separated interval remains: road={key[0]}, camera={key[1]}, split={slot['split']}, stage={slot['stage']}, remaining={slot['remaining']}"
                    )
                _, index, second = max(intervals)
                hint = None
            item = slot["camera"]["files"][index]
            time_key = (slot["task"]["id"], slot["camera"]["key"])
            if any(abs(second - old) < slot["min_gap"] for old in used_times[time_key]):
                continue
            used_times[time_key].append(second)
            return index, item, second, hint
        raise RuntimeError("Could not find a separated candidate")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        while any(slot["remaining"] for slot in slots):
            jobs = []
            for slot in slots:
                if not slot["remaining"]:
                    continue
                index, item, second, hint = prepare(slot)
                jobs.append(
                    (slot, index, item, second, hint, pool.submit(decode, item, second))
                )
            for slot, index, item, second, hint, future in jobs:
                try:
                    jpeg, small, dhash, lower, sharpness, mean = future.result()
                    duplicate = any(
                        (dhash ^ h).bit_count() <= 2
                        and (lower ^ lo).bit_count() <= 2
                        and float(np.abs(small.astype(np.int16) - previous).mean()) < 2
                        for h, lo, previous in signatures
                    )
                    if duplicate:
                        raise ValueError(
                            "Near-identical full frame and road foreground"
                        )
                    signatures.append((dhash, lower, small.astype(np.int16)))
                    task, camera = slot["task"], slot["camera"]
                    offset = second - item["start"]
                    name = f"r{task['id']:02d}_c{camera['key'].replace(':', '-')}_v{index:03d}_f{round(offset * item['fps']):07d}.jpg"
                    relative = Path("images") / slot["split"] / name
                    (output / relative).write_bytes(jpeg)
                    record = {
                        "image": relative.as_posix(),
                        "split": slot["split"],
                        "road_id": task["id"],
                        "road_name": task["name"],
                        "camera": camera["key"],
                        "direction": camera["direction"],
                        "stage": slot["stage"],
                        "selection_hint_unverified": hint,
                        "source_video": item["path"],
                        "source_file_index": index,
                        "source_size": item["size"],
                        "source_mtime_ns": item["mtime_ns"],
                        "seek_seconds": offset,
                        "nominal_source_frame": round(offset * item["fps"]),
                        "survey_second": second,
                        "survey_time_estimated": str(timedelta(seconds=round(second))),
                        "width": item["width"],
                        "height": item["height"],
                        "sharpness": sharpness,
                        "mean_intensity": mean,
                        "dhash": f"{dhash:016x}",
                        "image_sha256": hashlib.sha256(jpeg).hexdigest(),
                        "annotation_status": "unlabelled",
                    }
                    accepted.append(record)
                    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                    manifest.flush()
                    slot["remaining"] -= 1
                    if len(accepted) % 25 == 0:
                        print(
                            f"ACCEPTED {len(accepted)}/{args.total} elapsed={time.monotonic() - started:.0f}s rejected={sum(rejected.values())}",
                            flush=True,
                        )
                except (ValueError, subprocess.TimeoutExpired) as error:
                    rejected[str(error).split(":")[0]] += 1
                    errors.write(
                        json.dumps(
                            {
                                "source_video": item["path"],
                                "second": second,
                                "error": str(error),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    errors.flush()
    manifest.close()
    errors.close()
    assert len(accepted) == args.total
    with (output / "manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(accepted[0]))
        writer.writeheader()
        writer.writerows(accepted)
    summary = {
        "seed": args.seed,
        "total": len(accepted),
        "reused": len(existing),
        "new_images": len(accepted) - len(existing),
        "roads": dict(collections.Counter(r["road_name"] for r in accepted)),
        "splits": dict(collections.Counter(r["split"] for r in accepted)),
        "stages": dict(collections.Counter(r["stage"] for r in accepted)),
        "light_bins": dict(
            collections.Counter(light_bin(r["survey_second"]) for r in accepted)
        ),
        "target_hints_unverified": dict(
            collections.Counter(
                r["selection_hint_unverified"]
                for r in accepted
                if r["selection_hint_unverified"]
            )
        ),
        "rejected": dict(rejected),
        "elapsed_seconds": time.monotonic() - started,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "classes.json").write_text(
        json.dumps(CLASSES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "README.txt").write_text(
        f"未标注交通种子数据集：{len(accepted)}张。划分见summary.json。\n"
        "本目录没有训练标签，不能直接作为已标注YOLO数据集训练。类别线索来自旧模型计数事件，未经人工审核，不是真值。\n"
        "保留原始像素尺寸和既有视频文件分组；类别提示不是标签；不是跨道路泛化测试。\n"
        "FFmpeg输入侧精确seek抽帧，帧号和拍摄时间为源清单估算值，不是新增人工校准时间戳。\n"
        "去重为保守全画面+下半部哈希及灰度差检查；不保证所有语义相似图片都已去除。\n"
        "新增候选与同机位既有及新增候选保持间隔：短于5小时录像45秒，其他90秒（跨文件检查）。原1000张保持不变。\n"
        "后续需人工筛图、预标注和逐图审核；同一张图中可辨识的所有目标均应按统一规范标注。\n",
        encoding="utf-8",
    )
    print("COMPLETE " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
