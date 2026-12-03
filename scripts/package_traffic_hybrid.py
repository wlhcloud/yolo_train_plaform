"""Validate and package the completed pseudo-labelled seed dataset."""
import collections
import csv
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(os.environ.get('TRAFFIC_DATASET_OUTPUT', '/opt/YOLOv8Web-datasets/traffic-seed-1000-hybrid-20261201'))
while not (ROOT / 'summary.json').exists():
    time.sleep(10)
summary = json.loads((ROOT / 'summary.json').read_text())
rows = [json.loads(line) for line in (ROOT / 'manifest.jsonl').read_text().splitlines()]
assert summary['ok'] == len(rows) and not summary['errors'], summary
classes = json.loads((ROOT / 'classes.json').read_text())
counts, splits, flags, sizes = collections.Counter(), collections.Counter(), [], collections.Counter()
seen, source_splits = set(), {}
for row in rows:
    image_path = ROOT / row['image']
    assert hashlib.sha256(image_path.read_bytes()).hexdigest() == row['image_sha256']
    assert row['image_sha256'] not in seen
    seen.add(row['image_sha256'])
    with Image.open(image_path) as image:
        image.load()
        assert image.size == (row['width'], row['height'])
    previous_split = source_splits.setdefault(row['source_video'], row['split'])
    assert previous_split == row['split']
    stem = image_path.stem
    record = json.loads((ROOT / 'raw' / (stem + '.json')).read_text())
    row['annotation_status'] = 'automatic_pseudo_label_not_human_verified'
    row['annotation_model'] = 'nvidia/LocateAnything-3B'
    row['annotation_mode'] = 'hybrid'
    row['annotation_record'] = 'raw/' + stem + '.json'
    row['annotation_boxes'] = len(record['boxes'])
    sizes[str(record['inference_size'])] += 1
    lines = (ROOT / 'labels' / row['split'] / (stem + '.txt')).read_text().splitlines()
    assert len(lines) == len(record['boxes'])
    for line, box in zip(lines, record['boxes']):
        tokens = line.split()
        assert len(tokens) == 5
        class_id = int(tokens[0])
        assert 0 <= class_id < len(classes) and class_id == box['class_id']
        cx, cy, width, height = map(float, tokens[1:])
        assert 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1
        assert cx - width / 2 >= -0.000001 and cx + width / 2 <= 1.000001
        assert cy - height / 2 >= -0.000001 and cy + height / 2 <= 1.000001
        counts[class_id] += 1
    splits[row['split']] += 1
    reasons = list(record['warnings'])
    if not lines:
        reasons.append('empty_predictions_verify_background')
    # Flag highly overlapping objects of different classes without choosing a winner.
    boxes = record['boxes']
    for i, a in enumerate(boxes):
        for b in boxes[i+1:]:
            ax, ay, ar, ab = a['xyxy_1000']
            bx, by, br, bb = b['xyxy_1000']
            intersection = max(0, min(ar, br)-max(ax, bx))*max(0, min(ab, bb)-max(ay, by))
            union = (ar-ax)*(ab-ay)+(br-bx)*(bb-by)-intersection
            if union and intersection / union > 0.85:
                reasons.append('high_overlap_predictions_review')
                break
        else:
            continue
        break
    if reasons:
        flags.append({'image': row['image'], 'reasons': ';'.join(sorted(set(reasons))), 'boxes': len(lines), 'rejected': len(record['rejected'])})
expected_splits = collections.Counter(row['split'] for row in rows)
assert splits == expected_splits, splits
assert sum(counts.values()) == summary['boxes']
(ROOT / 'manifest.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
with (ROOT / 'manifest.csv').open('w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
# Omit path so Ultralytics resolves image paths against the YAML's own directory.
(ROOT / 'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/test\nnames:\n' + ''.join(f'  {i}: {name}\n' for i, name in enumerate(classes)), encoding='utf-8')
with (ROOT / 'review_queue.csv').open('w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=['image', 'reasons', 'boxes', 'rejected'])
    writer.writeheader()
    writer.writerows(flags)
validation = {'images_verified': len(rows), 'labels_verified': len(rows), 'split_counts': dict(splits), 'boxes_verified': sum(counts.values()), 'sha256_matches': len(seen), 'source_file_cross_split': 0, 'review_queue_images': len(flags), 'inference_sizes': dict(sizes), 'human_verified': False}
(ROOT / 'validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2))
(ROOT / 'README.txt').write_text('车辆识别预标注数据集（1000张）\n\n模型：NVIDIA LocateAnything-3B；原始 Hybrid；BF16/SDPA；完整15类联合提示词。\n这是机器预标注，尚未人工审核，不能视为真实标签。重点检查出租车/小客车、公交细分类和两轮车。\n\nimages 与 labels 按 train 800 / val 100 / test 100 保存，沿用按视频文件隔离的划分。\n图片保持原始尺寸；如推理发生显存不足则降分辨率重试，记录于 raw JSON。YOLO标签为归一化坐标。\n解压后使用 data.yaml 训练；classes.json 为中文类别与ID对应表。\nraw/ 保存每张原始回答、有效框、拒绝转换的框和警告；不含可信的目标置信度。\nreview_queue.csv 是格式异常、空预测及高重叠等自动筛查清单，未列入不代表标注正确。\npreviews/ 是部分标注预览，summary.json 是类别数量，validation.json 是文件与坐标校验结果。\n原始采样的 selection_hint_unverified 不作为训练标签。\n', encoding='utf-8')
previews = sorted((ROOT / 'previews').glob('*.jpg'))[:12]
canvas = Image.new('RGB', (1600, 4*330), '#202020')
draw = ImageDraw.Draw(canvas)
for index, path in enumerate(previews):
    with Image.open(path) as image:
        image.thumbnail((530, 300))
        x, y = (index % 3)*533, (index // 3)*330
        canvas.paste(image, (x, y))
        draw.text((x+4, y+302), path.stem[:48], fill='white')
canvas.save(ROOT / 'annotation-preview.jpg', quality=90)
archive = ROOT.with_suffix('.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and path.name != 'package.json':
            zipped.write(path, path.relative_to(ROOT))
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
(ROOT / 'package.json').write_text(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size, 'sha256': digest}, indent=2))
print(json.dumps({'validation': validation, 'archive': str(archive), 'sha256': digest}, ensure_ascii=False), flush=True)
