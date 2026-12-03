"""Resumable LocateAnything Hybrid pseudo-label export. Run in isolated model env."""
import collections
import gc
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoProcessor, AutoTokenizer

SOURCE = Path(os.environ.get('TRAFFIC_DATASET_SOURCE', '/opt/YOLOv8Web-datasets/traffic-seed-1000-20261201'))
OUT = Path(os.environ.get('TRAFFIC_DATASET_OUTPUT', str(SOURCE.parent / 'traffic-seed-1000-hybrid-20261201')))
MODEL = Path('/opt/YOLOv8Web-experiments/locateanything-20261201/model')
EN = ['passenger car', 'taxi', 'city bus', 'articulated bus', 'heavy truck',
      'light truck', 'coach bus', 'motorcycle', 'electric bicycle', 'bicycle',
      'food delivery electric bicycle', 'electric tricycle',
      'delivery cargo tricycle']
QUESTION = 'Locate all the instances that matches the following description: ' + '</c>'.join(EN) + '.'
PROMPT_VERSION = 'official-detect-13-v1'
OUT.mkdir(exist_ok=True)
for folder in ['raw', 'previews', 'labels/train', 'labels/val', 'labels/test']:
    (OUT / folder).mkdir(parents=True, exist_ok=True)
classes = json.loads((SOURCE / 'classes.json').read_text())[:len(EN)]
for name in ['manifest.jsonl', 'manifest.csv', 'video-groups.json']:
    shutil.copy2(SOURCE / name, OUT / name)
(OUT / 'classes.json').write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding='utf-8')
(OUT / 'prompt.json').write_text(json.dumps({'version': PROMPT_VERSION, 'question': QUESTION, 'categories': EN, 'source': 'https://huggingface.co/nvidia/LocateAnything-3B#supported-tasks--prompt-templates'}, ensure_ascii=False, indent=2), encoding='utf-8')
if not (OUT / 'images').exists():
    shutil.copytree(SOURCE / 'images', OUT / 'images', copy_function=shutil.copy2)
(OUT / 'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/test\nnames:\n' + ''.join(f'  {i}: {name}\n' for i, name in enumerate(classes)), encoding='utf-8')
(OUT / 'README.txt').write_text('LocateAnything-3B original Hybrid automatic pseudo-labels; NOT human verified ground truth.\nOfficial detection prompt with short category names, documented in prompt.json; class IDs in classes.json. Source video-file-separated splits retained.\nImages retain original resolution. Coordinates mapped from inference size; OOM retries use reduced size and are recorded.\nraw/*.json preserves model responses, unknown labels, invalid boxes and truncation warnings.\nReview taxi/passenger car and two-wheel classes carefully before training.\nRun YOLO with data.yaml.\n', encoding='utf-8')
torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
processor = AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
model = AutoModel.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True, attn_implementation='sdpa').to('cuda').eval()
print('MODEL_LOADED', flush=True)
rows = [json.loads(line) for line in (SOURCE / 'manifest.jsonl').read_text().splitlines()]
def infer(image):
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': QUESTION}]}]
    text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = processor.process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, return_tensors='pt').to('cuda')
    torch.manual_seed(2026)
    with torch.inference_mode():
        response = model.generate(pixel_values=inputs['pixel_values'].to(torch.bfloat16), input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], image_grid_hws=inputs.get('image_grid_hws'), tokenizer=tokenizer, max_new_tokens=8192, use_cache=True, generation_mode='hybrid', temperature=0.7, do_sample=True, top_p=0.9, repetition_penalty=1.1, verbose=False)
    answer = response[0] if isinstance(response, tuple) else response
    return str(answer)

for index, row in enumerate(rows):
    stem = Path(row['image']).stem
    raw_path = OUT / 'raw' / (stem + '.json')
    if raw_path.exists():
        previous = json.loads(raw_path.read_text())
        if (previous.get('status') == 'ok'
                and previous.get('question') == QUESTION
                and previous.get('image_sha256') == row['image_sha256']):
            continue
    begin = time.monotonic()
    image = Image.open(SOURCE / row['image']).convert('RGB')
    record = {'image': row['image'], 'image_sha256': row['image_sha256'], 'prompt_version': PROMPT_VERSION, 'mode': 'hybrid', 'question': QUESTION, 'original_size': image.size, 'warnings': []}
    try:
        for max_edge in [1920, 1280, 1024]:
            work = image.copy()
            work.thumbnail((max_edge, max_edge))
            try:
                answer = infer(work)
                record['inference_size'] = work.size
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                record['warnings'].append(f'oom_at_{max_edge}')
        else:
            raise RuntimeError('OOM at all inference resolutions')
        record['answer'] = answer
        boxes, rejected = [], []
        label = None
        token_pattern = r'<ref>(.*?)</ref>|<box>(.*?)</box>'
        for match in re.finditer(token_pattern, answer, re.S):
            if match.group(1) is not None:
                label = match.group(1).strip().lower().rstrip('.')
                continue
            payload = match.group(2)
            if payload.strip().lower() == 'none':
                continue
            values = re.fullmatch(r'<(\d+)><(\d+)><(\d+)><(\d+)>', payload.strip())
            if not values or label not in EN:
                rejected.append({'label': label, 'payload': payload, 'reason': 'unmapped_label_or_malformed_box'})
                continue
            x1, y1, x2, y2 = map(int, values.groups())
            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                rejected.append({'label': label, 'payload': payload, 'reason': 'invalid_coordinates'})
                continue
            boxes.append({'class_id': EN.index(label), 'label': label, 'xyxy_1000': [x1, y1, x2, y2]})
        if rejected:
            record['warnings'].append('rejected_predictions')
        if answer.count('<box>') != answer.count('</box>'):
            record['warnings'].append('incomplete_output')
        label_path = OUT / 'labels' / row['split'] / (stem + '.txt')
        lines = []
        for box in boxes:
            x1, y1, x2, y2 = box['xyxy_1000']
            lines.append(f"{box['class_id']} {(x1+x2)/2000:.6f} {(y1+y2)/2000:.6f} {(x2-x1)/1000:.6f} {(y2-y1)/1000:.6f}")
        label_path.write_text('\n'.join(lines) + ('\n' if lines else ''))
        record.update(status='ok', boxes=boxes, rejected=rejected)
        if index < 30 or index % 50 == 0:
            preview = image.copy()
            preview.thumbnail((1280, 1280))
            draw = ImageDraw.Draw(preview)
            for box in boxes:
                x1, y1, x2, y2 = box['xyxy_1000']
                xy = [x1*preview.width/1000, y1*preview.height/1000, x2*preview.width/1000, y2*preview.height/1000]
                draw.rectangle(xy, outline='red', width=2)
                draw.text(xy[:2], f"{box['class_id']}:{box['label']}", fill='yellow', stroke_width=1, stroke_fill='black')
            preview.save(OUT / 'previews' / (stem + '.jpg'))
    except Exception as error:
        record.update(status='error', error=repr(error))
    record['seconds'] = round(time.monotonic() - begin, 3)
    temporary = raw_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(raw_path)
    print(json.dumps({'done': index+1, 'total': len(rows), 'status': record['status'], 'boxes': len(record.get('boxes', [])), 'seconds': record['seconds'], 'warnings': record['warnings']}, ensure_ascii=False), flush=True)
    gc.collect()
    torch.cuda.empty_cache()

records = [json.loads(p.read_text()) for p in (OUT / 'raw').glob('*.json')]
counts = collections.Counter(b['class_id'] for r in records for b in r.get('boxes', []))
summary = {'images': len(rows), 'ok': sum(r['status'] == 'ok' for r in records), 'errors': [r['image'] for r in records if r['status'] != 'ok'], 'boxes': sum(counts.values()), 'class_counts': {classes[i]: counts[i] for i in range(len(classes))}, 'warning_images': sum(bool(r['warnings']) for r in records), 'annotation_status': 'automatic_pseudo_labels_not_human_verified'}
(OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print('COMPLETE ' + json.dumps(summary, ensure_ascii=False), flush=True)
