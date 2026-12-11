"""Left-right mirrored view of one frozen Train1400 DETR member on H600 or Test1000 (GPU inference, no labels).

The model input is mirrored and every row is mapped back with cx -> 1 - cx. Checkpoint, preprocessing,
precision, native postprocessor and row format follow the member's production exporter:
  C3     r38_round8_test_export.build('C3'): PIL bilinear 1024, ImageNet normalize, FP32, native Top300
  C4     research/r43_production/native_runtime.infer (called directly): unit range, FP32, native Top300
  R45*   research/r45/export_test1000.py: OpenCV bilinear 1024, model normalize, FP32, all 300x12 pairs
  ECDet  research/ecdet_production_20261210/export_test1000.py: config val loader, BF16 forward, FP32 Top300
Before the flip pass the first --parity images run unmirrored and are compared with the member's existing
frozen bank after the stream's pre-WBF policy. A mismatch stops the export with exit code 2.
"""
import argparse
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flip_rules as K  # noqa: E402

LOCK = 'runs/ops/mmd-next-stage-20261209.gpu.lock'
ECDET_RUN = 'runs/research/ecdet_x_migration_20261209'
DEFAULTS = {
    'C3': dict(source='runs/ops/rpsb-train-20261208/post-rgb/current/export/source/'
                      'DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035',
               config='runs/ops/r38-c3/train/effective_config.yml',
               checkpoint='runs/ops/r38-c3/train/final100-ema.pth'),
    'C4': dict(source='runs/ops/r43-production/source/DEIM',
               config='runs/incoming/r43-c4/train/effective_config.yml',
               checkpoint='runs/incoming/r43-c4/train/epoch100.pth'),
    'R45Final': dict(checkpoint='/mnt/mmdtraining/r45-large-1616-01/formal/native/exported_models/exported_last.pt'),
    'R45Best': dict(checkpoint='/mnt/mmdtraining/r45-large-1616-01/formal/native/exported_models/exported_best.pt'),
    'ECDet': dict(source=f'{ECDET_RUN}/source-guarded-04/ecdetseg',
                  config=f'{ECDET_RUN}/config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml',
                  checkpoint=f'{ECDET_RUN}/formal-final-20261209a/final.pth',
                  scripts=f'{ECDET_RUN}/formal-scripts-07'),
}
ECDET_CONFIG_SHA256 = '463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0'
CLASSES = ['person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car', 'ball', 'light', 'garbage can', 'uav', 'tricycle']
PARITY = dict(iou=.99, confidence=.01, matched_fraction=.98, reference_rows_per_image=100)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def images(root, split, test_root):
    """[(stem, path, width, height)] in frozen order: R11 H600 val.json or the Test1000 identity."""
    from PIL import Image
    if split == 'h600':
        doc = json.loads((root / 'runs/data/mmd-r11-coco/val.json').read_text())
        folder = root / 'datasets/Train2000/visible'
        items = [(Path(r['file_name']).stem, folder / r['file_name'], int(r['width']), int(r['height'])) for r in doc['images']]
        expected = 600
    else:
        identity = json.loads((root / 'runs/data/mmd-test1000-identity/identity.json').read_text())
        items = []
        for name in identity['official_visible_ids']:
            rec, path = identity['files'][name], test_root / name
            if not path.is_file() or path.stat().st_size != rec['bytes'] or sha(path) != rec['sha256']:
                raise RuntimeError(f'Test1000 file differs from identity: {name}')
            with Image.open(path) as im:
                items.append((Path(name).stem, path, *im.size))
        expected = 1000
    if len(items) != expected or len({s for s, *_ in items}) != expected or len({p.parent for _, p, *_ in items}) != 1:
        raise RuntimeError(f'{split} image list must have {expected} distinct stems in one folder')
    return items


def unused_import_shims():
    """Fail-loud stand-ins for imports the pinned DEIM trees load eagerly but inference never calls."""
    def fail(*_args, **_kwargs):
        raise RuntimeError('unused import shim was called')
    if importlib.util.find_spec('faster_coco_eval') is None:
        import pycocotools.mask
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        class UnusedCOCO(COCO):
            def __init__(self, *args, **kwargs):
                fail()

        class UnusedCOCOeval(COCOeval):
            def __init__(self, *args, **kwargs):
                fail()
        module, core = types.ModuleType('faster_coco_eval'), types.ModuleType('faster_coco_eval.core')
        module.__path__, core.__path__ = [], []
        module.COCO, module.COCOeval_faster, module.init_as_pycocotools = UnusedCOCO, UnusedCOCOeval, lambda: None
        core.mask = pycocotools.mask
        sys.modules.update({'faster_coco_eval': module, 'faster_coco_eval.core': core,
                            'faster_coco_eval.core.mask': pycocotools.mask})
    if importlib.util.find_spec('calflops') is None:
        module = types.ModuleType('calflops')
        module.calculate_flops = fail
        sys.modules['calflops'] = module


def raw_ok(raw, torch):
    if (tuple(raw['pred_logits'].shape) != (1, 300, 12) or tuple(raw['pred_boxes'].shape) != (1, 300, 4)
            or not (torch.isfinite(raw['pred_logits']).all() and torch.isfinite(raw['pred_boxes']).all())):
        raise FloatingPointError('Unexpected or non-finite native output')


def c3(a, torch):
    from PIL import Image, ImageOps
    from torchvision.transforms import functional as F
    unused_import_shims()
    sys.path.insert(0, str(a.source))
    from engine.core import YAMLConfig
    from research.r43_production.native_runtime import native_rows
    cfg = YAMLConfig(str(a.config), DINOv3STAs={'weights_path': None})
    cfg.tuning = cfg.resume = None
    y = cfg.yaml_cfg
    ops = y['val_dataloader']['dataset']['transforms']['ops']
    if (y['num_classes'] != 12 or y['eval_spatial_size'] != [1024, 1024] or ops[0].get('size') != [1024, 1024]
            or [o['type'] for o in ops] != ['Resize', 'ConvertPILImage', 'Normalize']):
        raise ValueError('C3 config differs from the frozen RGB1024 ImageNet-normalized export')
    mean, std = ops[2]['mean'], ops[2]['std']
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    if ck['last_epoch'] != 99 or ck['ema']['updates'] != 8790:
        raise ValueError('C3 checkpoint is not the Final100 EMA')
    model = cfg.model.cpu().eval()
    model.load_state_dict(ck['ema']['module'], strict=True)
    del ck
    post = cfg.postprocessor
    if post.num_classes != 12 or post.num_top_queries != 300 or not post.use_focal_loss:
        raise ValueError('C3 postprocessor contract changed')
    model, post = model.cuda(), post.cuda()

    def run(items, flip):
        for stem, path, w, h in items:
            with Image.open(path) as im:
                rgb = im.convert('RGB')
            if rgb.size != (w, h):
                raise ValueError(f'Image size differs for {stem}')
            if flip:
                rgb = ImageOps.mirror(rgb)
            x = F.normalize(F.to_tensor(F.resize(rgb, [1024, 1024])), mean, std)[None].cuda()
            raw = model(x)
            raw_ok(raw, torch)
            result = post(raw, torch.tensor([[w, h]], device='cuda'))[0]
            yield stem, native_rows({k: v.cpu().tolist() for k, v in result.items()}, w, h)
    return run


def c4(a, torch):
    from PIL import Image, ImageOps
    unused_import_shims()
    from research.r43_production.native_runtime import load_model, infer
    record = json.loads((a.root / 'research/r43_production/recipes.json').read_text())['checkpoint']
    model, post, _ = load_model(a.source, a.config, a.checkpoint, record)  # verifies checkpoint and loaded EMA SHA

    def run(items, flip):
        for stem, path, w, h in items:
            with Image.open(path) as im:
                if im.size != (w, h):
                    raise ValueError(f'Image size differs for {stem}')
                yield stem, infer(model, post, ImageOps.mirror(im.convert('RGB')) if flip else im)
    return run


def r45(a, torch):
    import cv2
    import numpy as np
    from PIL import Image
    from lightly_train._task_models.task_model_helpers import load_model
    from r7_rtdetr import candidate_box
    model = load_model(str(a.checkpoint), device='cuda').eval()
    if list(model.classes.values()) != CLASSES:
        raise ValueError('R45 class order differs')
    norm = model.image_normalize
    mean = torch.tensor(norm['mean'], device='cuda')[:, None, None]
    std = torch.tensor(norm['std'], device='cuda')[:, None, None]

    def run(items, flip):
        for stem, path, w, h in items:
            with Image.open(path) as im:
                if im.size != (w, h):
                    raise ValueError(f'Image size differs for {stem}')
                arr = np.asarray(im.convert('RGB'))
            if flip:
                arr = arr[:, ::-1]
            arr = cv2.resize(np.ascontiguousarray(arr), (1024, 1024), interpolation=cv2.INTER_LINEAR)
            x = torch.from_numpy(arr.copy()).to('cuda').permute(2, 0, 1).float() / 255
            raw = model(((x - mean) / std)[None])
            boxes, scores = raw.boxes[0].float().cpu(), raw.logits[0].sigmoid().float().cpu()
            if tuple(boxes.shape) != (300, 4) or tuple(scores.shape) != (300, 12):
                raise ValueError(f'Unexpected R45 output shapes for {stem}')
            rows = []
            for (cx, cy, bw, bh), ss in zip(boxes.tolist(), scores.tolist()):
                for c, score in enumerate(ss):
                    b = candidate_box(c, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), score)
                    if b is not None:
                        rows.append([b.category, *b.xywh, b.confidence])
            yield stem, rows
    return run


def ecdet(a, torch):
    sums = dict(line.split()[::-1] for line in (a.scripts / 'SHA256SUMS').read_text().splitlines() if line.strip())
    if sha(a.scripts / 'ecdet_adapter.py') != sums['ecdet_adapter.py'] or sha(a.config) != ECDET_CONFIG_SHA256:
        raise RuntimeError('ECDet adapter or config differs from the deployed Final50 export')
    sys.path[:0] = [str(a.source), str(a.scripts)]
    from engine.core import YAMLConfig
    from ecdet_adapter import native_to_rows
    payload = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    if payload['last_epoch'] != 49 or payload['ema']['updates'] != 35000:
        raise RuntimeError('final.pth is not the completed Final50 EMA')
    state = payload['ema']['module']
    del payload
    held = {}

    def loader(items, tag):
        # The production exporter's own val loader, pointed at a label-free image list.
        ann = a.out / f'images-{tag}.json'
        ann.write_text(json.dumps(dict(
            images=[dict(id=i + 1, file_name=p.name, width=w, height=h) for i, (_, p, w, h) in enumerate(items)],
            annotations=[], categories=[dict(id=i, name=n) for i, n in enumerate(CLASSES)])))
        cfg = YAMLConfig(str(a.config), device='cuda', output_dir=str(a.out), resume=None, tuning=None)
        if cfg.yaml_cfg.get('num_classes') != 12 or cfg.yaml_cfg.get('eval_spatial_size') != [1024, 1024]:
            raise RuntimeError('config must be the fixed RGB12 1024 model')
        ds = cfg.yaml_cfg['val_dataloader']
        ds['dataset']['img_folder'], ds['dataset']['ann_file'], ds['num_workers'] = str(items[0][1].parent), str(ann), 0
        cfg._val_dataloader = None
        if not held:
            model = cfg.model.to('cuda').eval()
            loaded = model.load_state_dict(state, strict=True)
            if loaded.missing_keys or loaded.unexpected_keys:
                raise RuntimeError('strict EMA load failed')
            post = cfg.postprocessor
            held.update(model=model, post=post.to('cuda') if hasattr(post, 'to') else post)
        result = cfg.val_dataloader
        if len(result.dataset) != len(items) or result.batch_size != 1:
            raise RuntimeError('ECDet loader does not match the image list')
        return result

    def run(items, flip):
        for samples, targets in loader(items, 'flip' if flip else 'parity'):
            stem, _, w, h = items[int(targets[0]['image_id'].item()) - 1]
            if tuple(samples.shape) != (1, 3, 1024, 1024) or [float(v) for v in targets[0]['orig_size'].tolist()] != [w, h]:
                raise RuntimeError(f'ECDet sample differs from the image list for {stem}')
            x = samples.to('cuda')
            if flip:
                x = x.flip(-1)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                out = held['model'](x)
            raw = {'pred_logits': out['pred_logits'].float(), 'pred_boxes': out['pred_boxes'].float()}
            raw_ok(raw, torch)
            r = held['post'](raw, torch.tensor([[w, h]], dtype=torch.float32, device='cuda'))[0]
            yield stem, native_to_rows(r, float(w), float(h))
    return run


ADAPTERS = {'C3': c3, 'C4': c4, 'R45Final': r45, 'R45Best': r45, 'ECDet': ecdet}


def parity(member, mine, reference):
    """Unmirrored rows of this run against the frozen bank, both after the stream's pre-WBF policy."""
    from e05_competition_eval import Box, iou
    from r9_cpu.d2_rt_duplicates_lib import nms

    def prepared(rows):
        return K.prepare(member, [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows], nms, .7)
    compared = matched = 0
    worst_conf = 0.0
    for stem, rows in mine.items():
        new = prepared(rows)
        for ref in sorted(prepared(reference[stem]), key=lambda b: -b.confidence)[:PARITY['reference_rows_per_image']]:
            compared += 1
            close = [b for b in new if b.category == ref.category and abs(b.confidence - ref.confidence) <= PARITY['confidence']]
            if close and max(iou(ref.xyxy, b.xyxy) for b in close) >= PARITY['iou']:
                matched += 1
                worst_conf = max(worst_conf, min(abs(b.confidence - ref.confidence) for b in close))
    fraction = matched / compared if compared else 0.0
    return dict(images=len(mine), reference_rows=compared, matched_rows=matched, matched_fraction=fraction,
                max_matched_confidence_gap=worst_conf, tolerance=PARITY,
                passed=bool(compared) and fraction >= PARITY['matched_fraction'])


def main(a):
    os.environ.setdefault('LIGHTLY_TRAIN_EVENTS_DISABLED', '1')
    os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
    a.root = a.root.resolve()
    os.chdir(a.root)
    sys.path.insert(0, str(a.root))
    for key in ('source', 'config', 'checkpoint', 'scripts'):
        value = getattr(a, key) or DEFAULTS[a.member].get(key)
        setattr(a, key, None if value is None else (Path(value) if Path(value).is_absolute() else a.root / value))
    if sha(a.checkpoint) != K.CHECKPOINT_SHA256[a.member]:
        raise RuntimeError(f'{a.member} checkpoint differs from the frozen production checkpoint')
    import r15_score
    items = images(a.root, a.split, a.test_root.resolve() if a.test_root else None)
    reference = r15_score.read(a.reference)
    if a.reference_key:
        reference = reference[a.reference_key]
    if not {s for s, *_ in items[:a.parity]} <= set(reference):
        raise RuntimeError('Reference bank does not cover the parity images')
    fd = os.open(a.root / LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise RuntimeError(f'shared GPU lock is held: {LOCK}')
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(2)
    started = time.monotonic()
    run = ADAPTERS[a.member](a, torch)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        check = parity(a.member, dict(run(items[:a.parity], False)), reference)
        (a.out / 'parity.json').write_text(json.dumps(check, indent=1))
        if not check['passed']:
            print(json.dumps(dict(member=a.member, split=a.split, parity=check)), flush=True)
            return 2
        values = {stem: K.unflip(rows) for stem, rows in run(items, True)}
    stems = [s for s, *_ in items]
    if set(values) != set(stems) or any(not rows or len(rows) > 3600 for rows in values.values()):
        raise RuntimeError('Flip export does not cover every image with valid rows')
    path = a.out / 'candidates.json.gz'
    path.write_bytes(gzip.compress(json.dumps({s: values[s] for s in stems}, allow_nan=False).encode(), mtime=0))
    report = dict(schema='mmd-flip-tta-view-v1', member=a.member, split='H600' if a.split == 'h600' else 'Test1000',
                  view='hflip', unflip='cx -> 1 - cx on clipped original-normalized cxcywh rows',
                  images=len(stems), image_stems=stems, rows=sum(map(len, values.values())), candidate_sha256=sha(path),
                  checkpoint_path=str(a.checkpoint), checkpoint_sha256=K.CHECKPOINT_SHA256[a.member],
                  exporter_sha256=sha(__file__), rules_sha256=sha(HERE / 'flip_rules.py'),
                  reference_path=str(a.reference), reference_sha256=sha(a.reference), parity=check,
                  row_format=['class', 'cx', 'cy', 'w', 'h', 'confidence'], labels_read=False,
                  seconds=time.monotonic() - started, peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                  peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20, exit_code=0)
    (a.out / 'report.json').write_text(json.dumps(report, indent=1, allow_nan=False))
    print(json.dumps({k: report[k] for k in ('member', 'split', 'images', 'rows', 'candidate_sha256', 'seconds')}), flush=True)
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--root', type=Path, required=True, help='project root on the GPU host')
    p.add_argument('--member', choices=K.MEMBERS, required=True)
    p.add_argument('--split', choices=('h600', 'test1000'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True, help="the member's existing frozen bank for this split")
    p.add_argument('--reference-key', default='', help="top-level key holding {stem: rows}, e.g. 'rows' for ECDet H600")
    p.add_argument('--test-root', type=Path, help='Test1000 root containing visible/ (test1000 only)')
    p.add_argument('--parity', type=int, default=16)
    for name in ('source', 'config', 'checkpoint', 'scripts'):
        p.add_argument('--' + name, help='override the default tx path')
    args = p.parse_args()
    if args.split == 'test1000' and not args.test_root:
        p.error('--test-root is required for test1000')
    sys.exit(main(args))
