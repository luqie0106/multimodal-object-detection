"""R11 pinned DEIM-D-FINE adapter: official model/loss/epoch, MMD data and lifecycle.

No action is launched on import. Formal training and CUDA smoke are manual jobs.
"""
import argparse
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path, PureWindowsPath
import re
import sys
from time import perf_counter

from e05_competition_eval import CLASSES, read_labels, valid_box
from r4b_collect_candidates import digest, save_candidates
from train_bt import atomic_write, read_lines, rebase, verify_split

ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / 'mmd_r11_deim.json'
DATA_ROOT = ROOT / 'runs/data/mmd-r11-coco'
UPSTREAM = ROOT / 'external/DEIM'
REGISTRY = ROOT / 'weights/pretrained/deim/registry.json'
CLASS_HEAD = re.compile(r'decoder\.(?:denoising_class_embed\.weight|enc_score_head\.(?:weight|bias)|dec_score_head\.\d+\.(?:weight|bias))')
DERIVED_BUFFERS = {'decoder.anchors', 'decoder.valid_mask'}


def write_json(path, value):
    atomic_write(Path(path), (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode())


def recipe(profile):
    plan = json.loads(RECIPE.read_bytes())
    if plan['schema'] != 'mmd-r11-deim-v1' or plan['epochs'] != 100:
        raise ValueError('Expected registered R11 100-epoch DEIM recipe')
    matches = [p for p in plan['smoke_profiles'] if p['id'] == profile]
    if len(matches) != 1:
        raise ValueError('Unknown registered smoke profile: ' + profile)
    return plan, matches[0]


def coco_document(images, label_reader):
    """Copy official normalized labels to COCO pixel xywh without editing GT files."""
    output = {'images': [], 'annotations': [], 'categories': [
        {'id': i, 'name': name} for i, name in enumerate(CLASSES)]}
    for image_id, path, width, height in images:
        output['images'].append({'id': image_id, 'file_name': path.name, 'width': width, 'height': height})
        for box in label_reader(path.stem):
            x, y, w, h = box.xywh
            output['annotations'].append({'id': len(output['annotations']) + 1, 'image_id': image_id,
                'category_id': box.category, 'bbox': [(x-w/2)*width, (y-h/2)*height, w*width, h*height],
                'area': w*width*h*height, 'iscrowd': 0})
    return output


def prepared(data_root=DATA_ROOT):
    record = json.loads((data_root / 'manifest.json').read_bytes())
    if record['counts'] != {'train': 1400, 'val': 600} or record['classes'] != list(CLASSES):
        raise ValueError('DEIM data must be the frozen Train1400/H600')
    for name, expected in record['annotation_sha256'].items():
        if digest(data_root / name) != expected:
            raise ValueError('COCO annotation identity changed: ' + name)
    verify_split(ROOT / '.e02-split')
    return record


def prepare(a):
    from PIL import Image
    verify_split(ROOT / '.e02-split')
    if a.data_root.exists():
        old = prepared(a.data_root)
        if old['dataset'] != str(a.dataset.resolve(strict=True)):
            raise ValueError('Prepared COCO belongs to a different dataset root')
        print('Verified existing frozen COCO conversion:', a.data_root)
        return old
    dataset = a.dataset.resolve(strict=True)
    split = ROOT / '.e02-split'
    lists = {'train': read_lines(split / 'multimodal_train_70.txt'),
             'val': read_lines(split / 'multimodal_val_30.txt')}
    paths = {key: [Path(rebase(line, dataset)) for line in values] for key, values in lists.items()}
    stems = {key: [p.stem.casefold() for p in values] for key, values in paths.items()}
    if (len(stems['train']) != 1400 or len(stems['val']) != 600 or
            len(set(stems['train']) | set(stems['val'])) != 2000):
        raise ValueError('Frozen image identity is not disjoint 1400/600')
    all_paths = sorted(paths['train'] + paths['val'], key=lambda p: p.stem)
    ids = {p.stem: i+1 for i, p in enumerate(all_paths)}
    dimensions, input_hashes = {}, {}
    for p in all_paths:
        with Image.open(p) as image:
            dimensions[p.stem] = image.size
            if image.mode != 'RGB':
                raise ValueError('Official RGB training image is not RGB: ' + str(p))
        label = dataset / 'labels' / (p.stem + '.txt')
        input_hashes[p.stem] = {'image': digest(p), 'label': digest(label)}
    a.data_root.mkdir(parents=True)
    for key, rows in paths.items():
        doc = coco_document([(ids[p.stem], p, *dimensions[p.stem]) for p in rows],
                            lambda stem: read_labels(dataset / 'labels' / (stem + '.txt'))[0])
        write_json(a.data_root / f'{key}.json', doc)
    record = {'schema': 'mmd-r11-coco-v1', 'dataset': str(dataset), 'classes': list(CLASSES),
        'counts': {key: len(rows) for key, rows in paths.items()},
        'stems': {key: [p.stem for p in rows] for key, rows in paths.items()},
        'annotation_sha256': {f'{key}.json': digest(a.data_root / f'{key}.json') for key in paths},
        'input_sha256': input_hashes,
        'conversion': '0-based fixed 12 category IDs; original labels copied to pixel xywh; upstream COCO loader clips training boxes to the image, original labels stay unchanged'}
    write_json(a.data_root / 'manifest.json', record)
    return record


def runtime(a):
    plan, profile = recipe(a.profile)
    from r11_deim_setup import prepare_source
    if a.upstream.resolve() != UPSTREAM.resolve() or not a.upstream.is_dir():
        raise ValueError('Runtime requires the registered DEIM source directory from Setup')
    prepare_source(plan)
    sys.path.insert(0, str(a.upstream.resolve()))
    import engine
    if Path(engine.__file__).resolve() != (a.upstream / 'engine/__init__.py').resolve():
        raise ValueError('Imported a different engine package')
    from r12_deim_transforms import install
    install()
    return plan, profile


def weights(a, plan, profile):
    registry = json.loads(a.registry.read_bytes())
    entry = registry['weights'][profile['scale']]
    path = ROOT / entry['path']
    if (registry['commit'] != plan['commit'] or entry['url'] != plan['weights'][profile['scale']]
            or digest(path) != entry['sha256']):
        raise ValueError('Official initialization URL/hash/registered source differs')
    return path, entry


def configuration(a, run):
    from engine.core import YAMLConfig
    plan, p = recipe(a.profile)
    data = prepared(a.data_root)
    cfg = YAMLConfig(str(a.upstream / f'configs/deim_dfine/deim_hgnetv2_{p["scale"].lower()}_coco.yml'))
    d = cfg.yaml_cfg
    d.pop('__include__', None)  # Already resolved; relative includes must not escape into the run directory.
    d.update(num_classes=12, remap_mscoco_category=False, device='cuda', use_amp=True,
        use_ema=True, sync_bn=False, output_dir=str(run), epoches=plan['epochs'],
        seed=plan['seed'], flat_epoch=plan['flat_epoch'], no_aug_epoch=plan['no_aug_epoch'])
    d['HGNetv2']['pretrained'] = False
    d['eval_spatial_size'] = [p['imgsz'], p['imgsz']]
    factor = p['batch'] * p['accumulate'] / plan['learning_rate_reference_batch']
    d['optimizer']['lr'] *= factor
    for group in d['optimizer']['params']:
        if 'lr' in group:
            group['lr'] *= factor
    for key in ('train_dataloader', 'val_dataloader'):
        loader = d[key]
        # Keep the inherited key: upstream load_config has a shared cfg default,
        # so deleting total_batch_size here does not delete it on the second load.
        # This launcher is single-GPU; official total/rank conversion preserves batch.
        loader.pop('batch_size', None)
        loader.update(total_batch_size=p['batch'] if key == 'train_dataloader' else 1,
                      num_workers=plan['workers'])
        loader['dataset'].update(img_folder=str(Path(data['dataset']) / 'visible'),
            ann_file=str(a.data_root.resolve() / ('train.json' if key == 'train_dataloader' else 'val.json')))
        for op in loader['dataset']['transforms']['ops']:
            if op['type'] == 'Resize': op['size'] = [p['imgsz'], p['imgsz']]
            if op['type'] == 'Mosaic': op['output_size'] = p['imgsz'] // 2
    stop = plan['epochs'] - plan['no_aug_epoch']
    d['train_dataloader']['dataset']['transforms']['policy']['epoch'] = [4, plan['flat_epoch'], stop]
    d['train_dataloader']['collate_fn'].update(base_size=p['imgsz'], base_size_repeat=None,
        mixup_epochs=[4, plan['flat_epoch']], stop_epoch=stop)
    d['warmup_iter'] = 3 * (1400 // p['batch'])
    # YAMLConfig copies top-level attributes in __init__; reconstruct so they agree with overrides.
    config_path = run / 'effective_config.yml'  # JSON syntax is valid YAML; upstream enforces this suffix.
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != d:
            raise ValueError('Effective DEIM configuration changed')
    else:
        write_json(config_path, d)
    return YAMLConfig(str(config_path)), plan, p


def transfer(model, checkpoint):
    import torch
    source = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = source['ema']['module'] if 'ema' in source else source['model']
    current, matched, skipped = model.state_dict(), {}, []
    for key, target in current.items():
        if key in DERIVED_BUFFERS:
            skipped.append(key)  # Regenerated from registered input size, not pretrained geometry.
            continue
        if key not in state:
            raise ValueError('Pretrained nonoptional tensor absent: ' + key)
        if state[key].shape == target.shape:
            matched[key] = state[key]
        elif CLASS_HEAD.fullmatch(key):
            skipped.append(key)
        else:
            raise ValueError('Pretrained backbone/decoder tensor shape differs: ' + key)
    if not skipped or not any('score_head' in key and state[key].shape[0] == 80 for key in skipped):
        raise ValueError('Expected official COCO-80 initialization and explicit new 12-class heads')
    result = model.load_state_dict(matched, strict=False)
    if set(result.missing_keys) != set(skipped) or result.unexpected_keys:
        raise ValueError('Unexpected pretrained transfer omissions')
    return {'matched_tensors': len(matched),
            'reinitialized_class_tensors': [k for k in skipped if k not in DERIVED_BUFFERS],
            'regenerated_spatial_buffers': sorted(set(skipped) & DERIVED_BUFFERS)}


def identity(a, plan, p, entry):
    return {'protocol': 'mmd-r11-deim-run-v1', 'run': a.name, 'profile': p,
        'recipe_sha256': digest(RECIPE), 'initialization': entry,
        'upstream_commit': plan['commit'], 'data_manifest_sha256': digest(a.data_root / 'manifest.json'),
        'train_images': 1400, 'validation_images': 600, 'epochs': plan['epochs'],
        'source_sha256': {n: digest(ROOT / n) for n in ('r11_deim.py', 'r11_deim_runtime.py', 'r12_deim_transforms.py')}}


def stop(a):
    if a.stop_file is not None and a.stop_file.is_file():
        raise SystemExit(75)


def inspect_checkpoint(a, complete=False):
    import torch
    from r11_deim_runtime import assert_fp32
    plan, p = recipe(a.profile)
    _, entry = weights(a, plan, p)
    run = ROOT / 'runs/rgbdt' / a.name
    ckpt = torch.load(run / 'last.pth', map_location='cpu', weights_only=False)
    if ckpt['r11_identity'] != identity(a, plan, p, entry):
        raise ValueError('DEIM checkpoint run/data/initialization/source identity changed')
    epochs = ckpt['last_epoch'] + 1
    if (epochs != plan['epochs'] if complete else not 1 <= epochs < plan['epochs']):
        raise ValueError('Unexpected DEIM checkpoint epoch')
    for key in ('model', 'ema', 'optimizer'):
        if not ckpt[key]: raise ValueError('Missing checkpoint state: ' + key)
        assert_fp32(ckpt[key], key)
    if not ckpt['scaler'] or not ckpt['optimizer']['state'] or 'last_iter' not in ckpt['lr_scheduler']:
        raise ValueError('Incomplete AMP/optimizer/scheduler resume state')
    optimizer_steps = max(float(state['step'].item()) for state in ckpt['optimizer']['state'].values())
    if optimizer_steps <= 0: raise ValueError('No applied AdamW steps in checkpoint')
    expected_iter = epochs * (1400 // p['batch']) - 1
    if ckpt['lr_scheduler']['last_iter'] != expected_iter:
        raise ValueError('Scheduler position differs from committed epoch')
    return {'run': a.name, 'path': str(run / 'last.pth'), 'checkpoint_sha256': digest(run / 'last.pth'),
        'completed_epochs': epochs, 'train_images': 1400, 'validation_images': 600,
        'ema_updates': ckpt['ema']['updates'], 'last_iter': expected_iter,
        'optimizer_steps_max': optimizer_steps,
        'lrs': [group['lr'] for group in ckpt['optimizer']['param_groups']],
        'elapsed_seconds': ckpt['elapsed_seconds'], 'peak_reserved_mib': ckpt['peak_reserved_mib'],
        'device_total_mib': ckpt['device_total_mib'], 'epoch_metrics': ckpt['epoch_metrics']}


def fit(a):
    import torch
    from engine.solver._solver import BaseSolver
    from engine.solver import det_engine
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.misc import dist_utils
    from r11_deim_runtime import (epoch_function, cpu_state, assert_fp32,
        capture_rng, restore_rng, tracked_schedule)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
    plan, p = recipe(a.profile)
    initial, entry = weights(a, plan, p)
    run = ROOT / 'runs/rgbdt' / a.name
    if not a.resume: run.mkdir(parents=True)
    saved = inspect_checkpoint(a) if a.resume else None
    if saved and a.interrupt_after_epoch and a.interrupt_after_epoch <= saved['completed_epochs']:
        raise ValueError('Planned resume interruption must advance beyond the committed epoch')
    cfg, plan, p = configuration(a, run)
    dist_utils.setup_seed(plan['seed'])
    cfg.tuning = None if a.resume else str(initial)
    cfg.resume = None

    class Solver(BaseSolver):
        def load_tuning_state(self, path):
            self.transfer_record = transfer(self.model, path)

    solver = Solver(cfg)
    solver.train()
    from r12_deim_transforms import configure_workers
    configure_workers(cfg)
    count = len(solver.train_dataloader)
    Schedule = tracked_schedule(FlatCosineLRScheduler)
    solver.lr_scheduler = Schedule(solver.optimizer, lr_gamma=cfg.lr_gamma, iter_per_epoch=count,
        total_epochs=plan['epochs'], warmup_iter=cfg.warmup_iter,
        flat_epochs=plan['flat_epoch'], no_aug_epochs=plan['no_aug_epoch'])
    prior_elapsed = 0.
    if saved:
        ckpt = torch.load(run / 'last.pth', map_location='cpu', weights_only=False)
        solver.load_state_dict(ckpt)
        if solver.last_epoch + 1 != saved['completed_epochs'] or solver.ema.updates != saved['ema_updates']:
            raise ValueError('Resume failed to restore committed epoch/EMA')
        if [g['lr'] for g in solver.optimizer.param_groups] != saved['lrs']:
            raise ValueError('Resume failed to restore optimizer learning rates')
        if solver.scaler.state_dict() != ckpt['scaler'] or solver.lr_scheduler.last_iter != saved['last_iter']:
            raise ValueError('Resume failed to restore AMP scale or scheduler position')
        restore_rng(ckpt['rng'])
        prior_elapsed = ckpt['elapsed_seconds']
    elif (run / 'provenance.json').exists():
        raise FileExistsError(run / 'provenance.json')
    else:
        write_json(run / 'provenance.json', {**identity(a, plan, p, entry),
            'transfer': solver.transfer_record, 'effective_batch': p['batch'] * p['accumulate'],
            'differences_from_official': ['fixed spatial size for 8GB memory', 'linear LR scaling from batch32',
                '100 epochs with flat50/noaug12, three-epoch warmup',
                'no validation-selected rollback; save final effective epoch; official DenseO2O/MAL/FDR retained',
                'batch1 mixup rolls one image onto itself; gradient accumulation does not reproduce batch2 BN/mixup']})
    train_epoch, patched_source = epoch_function(det_engine)
    (run / 'epoch_lifecycle_source.py').write_text(patched_source, encoding='utf-8')
    start = perf_counter()
    print('R11_DEIM_START ' + json.dumps({'completed_epochs': solver.last_epoch + 1,
        'ema_updates': solver.ema.updates, 'lrs': [g['lr'] for g in solver.optimizer.param_groups]}), flush=True)
    for epoch in range(solver.last_epoch + 1, plan['epochs']):
        stop(a)
        torch.cuda.reset_peak_memory_stats()
        epoch_start = perf_counter()
        solver.train_dataloader.set_epoch(epoch)
        values = train_epoch(True, solver.lr_scheduler, solver.model, solver.criterion,
            solver.train_dataloader, solver.optimizer, solver.device, epoch,
            max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=solver.ema, scaler=solver.scaler,
            lr_warmup_scheduler=solver.lr_warmup_scheduler, writer=solver.writer,
            accumulate=p['accumulate'], boundary=lambda: stop(a))
        if not all(isfinite(float(v)) for v in values.values()): raise ValueError('Nonfinite epoch metrics')
        solver.last_epoch = epoch
        state = cpu_state(solver.state_dict())
        for key in ('model', 'ema', 'optimizer'): assert_fp32(state[key], key)
        state.update(r11_identity=identity(a, plan, p, entry), rng=capture_rng(),
            elapsed_seconds=prior_elapsed+perf_counter()-start,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            device_total_mib=torch.cuda.get_device_properties(0).total_memory / 2**20,
            epoch_metrics=values)
        buffer = io.BytesIO(); torch.save(state, buffer); atomic_write(run / 'last.pth', buffer.getvalue())
        row = {'epoch': epoch+1, 'epoch_seconds': perf_counter()-epoch_start,
            'peak_reserved_mib': state['peak_reserved_mib'], 'ema_updates': solver.ema.updates,
            'lrs': [g['lr'] for g in solver.optimizer.param_groups], 'metrics': values}
        with (run / 'epochs.jsonl').open('a') as f: f.write(json.dumps(row, allow_nan=False)+'\n')
        print('R11_DEIM_EPOCH ' + json.dumps(row), flush=True)
        if a.interrupt_after_epoch == epoch+1: raise SystemExit(75)
    write_json(run / 'complete.json', inspect_checkpoint(a, complete=True))


def collect(a):
    import torch
    from PIL import Image
    from torchvision.transforms import functional as F
    from r7_rtdetr import candidate_box
    done = inspect_checkpoint(a, complete=not a.smoke_preview)
    if a.smoke_preview and done['completed_epochs'] != 2:
        raise ValueError('Smoke preview requires resumed epoch2')
    run = ROOT / 'runs/rgbdt' / a.name
    cfg, _, p = configuration(a, run)
    model = cfg.model
    ckpt = torch.load(run / 'last.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['ema']['module'], strict=True)
    model = model.cuda().eval()
    data = prepared(a.data_root)
    stems = data['stems']['val'][::25] if a.smoke_preview else data['stems']['val']
    images = {p.stem: p for p in (Path(data['dataset']) / 'visible').iterdir() if p.is_file()}
    primary, native = {}, {}
    for i, stem in enumerate(stems):
        stop(a)
        with Image.open(images[stem]) as im:
            tensor = F.to_tensor(F.resize(im.convert('RGB'), [p['imgsz'], p['imgsz']])).unsqueeze(0).cuda()
        with torch.inference_mode():
            outputs = model(tensor)
        logits = outputs['pred_logits'][0].float().sigmoid()
        boxes = outputs['pred_boxes'][0].float()
        if logits.shape != (300, 12) or boxes.shape != (300, 4):
            raise ValueError('DEIM query/class/coordinate tensor shape differs from the registered protocol')
        scores, labels = logits.max(-1)
        def rows(indices, categories, confidence):
            output = []
            for q, c, score in zip(indices, categories, confidence):
                if score < .001: continue
                cx, cy, w, h = boxes[q].tolist()
                box = candidate_box(int(c), (cx-w/2, cy-h/2, cx+w/2, cy+h/2), float(score))
                if box is not None: output.append(box)
            return output
        primary[stem] = rows(range(len(boxes)), labels.tolist(), scores.tolist())
        native_scores, index = logits.flatten().topk(300)
        native[stem] = rows((index//12).tolist(), (index%12).tolist(), native_scores.tolist())
        if (i+1) % 100 == 0: print(f'DEIM export {i+1}/{len(stems)}', flush=True)
    a.output.mkdir(parents=True, exist_ok=False)
    for root, values, protocol in ((a.output, primary, 'one-best-class-per-query'),
                                   (a.output / 'native', native, 'official-flattened-query-class-top300')):
        root.mkdir(exist_ok=True)
        cache = root / 'candidates.json.gz'; save_candidates(cache, values)
        write_json(root / 'report.json', {'protocol': 'mmd-r11-deim-candidates-v1', 'scope': 'holdout',
            'images': len(stems), 'image_stems': stems, 'classes': list(CLASSES), 'preview': a.smoke_preview,
            'checkpoint_sha256': done['checkpoint_sha256'], 'candidate_sha256': digest(cache),
            'training_images': 1400, 'head': protocol, 'nms': False,
            'prediction_options': {'imgsz': p['imgsz'], 'resize': 'square scale-fill', 'conf': .001,
                'max_queries': 300, 'half': False, 'single_label_per_query': root == a.output}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'preflight', 'fit', 'inspect', 'collect'))
    parser.add_argument('--name', default='mmd-r11-deim-preflight')
    parser.add_argument('--profile', default='L-1024-b2')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/Train2000')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--upstream', type=Path, default=UPSTREAM)
    parser.add_argument('--registry', type=Path, default=REGISTRY)
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--interrupt-after-epoch', type=int, choices=(1, 2))
    parser.add_argument('--complete', action='store_true')
    parser.add_argument('--smoke-preview', action='store_true')
    parser.add_argument('--output', type=Path)
    a = parser.parse_args()
    if a.mode == 'prepare': prepare(a); return
    if a.mode == 'inspect':
        print('R11_DEIM_CHECKPOINT ' + json.dumps(inspect_checkpoint(a, complete=a.complete))); return
    runtime(a)
    if a.mode == 'preflight':
        import torch
        plan, p = recipe(a.profile); path, entry = weights(a, plan, p)
        run = ROOT / 'runs/val/mmd-r11-deim-preflight' / a.profile
        run.mkdir(parents=True, exist_ok=True)
        cfg, _, _ = configuration(a, run)
        result = {**identity(a, plan, p, entry), 'transfer': transfer(cfg.model, path),
            'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(),
            'parameters': sum(v.numel() for v in cfg.model.parameters())}
        write_json(run / 'preflight.json', result); print(json.dumps(result)); return
    if a.mode == 'fit': fit(a)
    elif a.mode == 'collect':
        if a.output is None: parser.error('collect requires --output')
        collect(a)


if __name__ == '__main__':
    main()
