"""R45 LT-DETR native candidate export on the official Test1000 visible images (GPU, inference only).

Same per-image path as research/r45/runtime.py export (OpenCV bilinear 1024x1024, ImageNet normalize, FP32, raw
300 queries x 12 classes, no NMS, threshold 0, candidate_box clipping); only the image list differs. Image order and
file hashes come from the frozen Test1000 identity. No labels, no AP, no tuning. One cache per checkpoint, generated once.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CLASSES = ['person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car', 'ball', 'light', 'garbage can', 'uav', 'tricycle']
IDENTITY_SHA256 = None  # recorded in the report; the identity file itself is verified file-by-file


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(a):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from lightly_train._task_models.task_model_helpers import load_model
    from r7_rtdetr import candidate_box

    torch.set_num_threads(2)
    identity_path = ROOT / 'runs/data/mmd-test1000-identity/identity.json'
    identity = json.loads(identity_path.read_text())
    ids = identity['official_visible_ids']
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise RuntimeError('Test1000 identity must list 1000 distinct visible images')
    if a.limit:
        ids = ids[:a.limit]
    images = a.test_root / 'visible'
    for name in ids:
        rec = identity['files'][name]
        p = a.test_root / name
        if not p.is_file() or p.stat().st_size != rec['bytes'] or sha(p) != rec['sha256']:
            raise RuntimeError(f'Test1000 file differs from identity: {name}')
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    model = load_model(str(a.checkpoint), device='cuda').eval()
    if list(model.classes.values()) != CLASSES:
        raise RuntimeError('Checkpoint class order differs from the MMD classes')
    norm = model.image_normalize
    mean = torch.tensor(norm['mean'], device='cuda')[:, None, None]
    std = torch.tensor(norm['std'], device='cuda')[:, None, None]
    values, dims = {}, {}
    with torch.inference_mode():
        for i, name in enumerate(ids):
            p = a.test_root / name
            stem = p.stem
            im = Image.open(p)
            width, height = im.size
            arr = cv2.resize(np.asarray(im.convert('RGB')), (1024, 1024), interpolation=cv2.INTER_LINEAR)
            x = torch.from_numpy(arr.copy()).to('cuda').permute(2, 0, 1).float() / 255
            raw = model(((x - mean) / std)[None])
            boxes = raw.boxes[0].float().cpu()
            scores = raw.logits[0].sigmoid().float().cpu()
            if tuple(boxes.shape) != (300, 4) or tuple(scores.shape) != (300, 12):
                raise RuntimeError(f'Unexpected raw output shapes {tuple(boxes.shape)} {tuple(scores.shape)}')
            rows = []
            for b, ss in zip(boxes.tolist(), scores.tolist()):
                cx, cy, w, h = b
                for c, score in enumerate(ss):
                    row = candidate_box(c, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), score)
                    if row is not None:
                        rows.append([row.category, *row.xywh, row.confidence])
            values[stem] = rows
            dims[stem] = [width, height]
            if (i + 1) % 100 == 0:
                (a.out / 'progress.json').write_text(json.dumps({'done': i + 1, 'of': len(ids), 'seconds': time.time() - started}))
    out = a.out / 'candidates.json.gz'
    with gzip.open(out, 'wt', encoding='utf-8') as f:
        json.dump(values, f, allow_nan=False)
    report = dict(split='Test1000', images=len(values), image_stems=list(values), classes=CLASSES,
                  candidate_sha256=sha(out), checkpoint_path=str(a.checkpoint), checkpoint_sha256=sha(a.checkpoint),
                  role=a.role, identity_path=str(identity_path.relative_to(ROOT)), identity_sha256=sha(identity_path),
                  source_sha256=sha(__file__), emitted_rows={s: len(r) for s, r in values.items()}, dimensions=dims,
                  candidate_contract=dict(input_size=[1024, 1024], normalization=norm, precision='FP32', color='RGB',
                                          topk=None, queries=300, classes_per_query=12, nms=False, threshold=0.,
                                          coordinates='clipped-original-normalized-cxcywh'),
                  row_format=['class', 'cx', 'cy', 'w', 'h', 'confidence'], labels_read=False, seconds=time.time() - started,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20, exit_code=0)
    (a.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({'role': a.role, 'images': len(values), 'candidate_sha256': report['candidate_sha256'], 'seconds': report['seconds']}), flush=True)


if __name__ == '__main__':
    os.environ['LIGHTLY_TRAIN_EVENTS_DISABLED'] = '1'
    os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--role', choices=('Final', 'Best'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--test-root', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    try:
        main(args)
    except BaseException as exc:
        if args.out.exists():
            (args.out / 'failure.json').write_text(json.dumps({'error': repr(exc), 'traceback': traceback.format_exc(), 'exit_code': 1}, indent=2))
        raise
