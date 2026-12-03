"""Portable official DEIM-D-FINE-X O365->COCO, Train1400 RGB1024 Final100 EMA.

No accelerator, download, or dependency installation on import. See --help and
docs/MMD_R39_claude_handoff.md for independent CPU preparation and GPU admission.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import io
import json
from math import ceil, isfinite
import os
from pathlib import Path, PureWindowsPath
import sys
from time import perf_counter

from e05_competition_eval import CLASSES, Box
from r11_deim import CLASS_HEAD, DERIVED_BUFFERS, write_json
from r39_assets import ROOT, CONFIG, COMMIT, ARCHIVE_SHA, WEIGHT_SHA, digest, recipe, source, weight
from r39_runtime import assert_fp32, cpu_state, capture_rng, restore, schedule_class
from train_bt import atomic_write, verify_split

SOURCES = ('r39_c4.py', 'r39_runtime.py', 'r39_assets.py', 'r39_checks.py', 'r11_deim.py',
           'r11_deim_runtime.py', 'r12_deim_transforms.py', 'r4b_collect_candidates.py',
           'train_bt.py', 'e05_competition_eval.py')


def plan(a):
    p = recipe(a.config)
    p.update(batch_size=a.batch_size, accumulate=a.accumulate, workers=a.workers)
    if a.batch_size < 1 or 1400 % a.batch_size or a.accumulate < 1 or a.workers < 0:
        raise ValueError('Positive batch must divide1400; positive accumulation; workers>=0')
    if a.batch_size * a.accumulate != 16:
        raise ValueError('C4 effective batch is frozen at16; choose physical batch/accumulation before training')
    return p


def runtime(a):
    hashes = source(a.archive, a.src)
    sys.path.insert(0, str(a.src.resolve()))
    import torch
    import torchvision
    import engine
    from r39_runtime import transforms
    if Path(engine.__file__).resolve() != (a.src / 'engine/__init__.py').resolve():
        raise ValueError('A different engine was imported')
    hooks = transforms()
    # C4 pin explicitly imports torch._dynamo inside is_compile; no global shim.
    from engine.misc.dist_utils import is_compile
    if is_compile(torch.nn.Linear(1, 1)):
        raise ValueError('Unexpected compiled model')
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from importlib.metadata import version
    return {'python': sys.version, 'torch': torch.__version__, 'torchvision': torchvision.__version__,
            'cuda_build': torch.version.cuda, 'transforms': hooks,
            'dependencies': {n: version(n) for n in ('numpy', 'PyYAML', 'scipy', 'faster-coco-eval', 'tensorboard')},
            'upstream_config_sha256': hashes[CONFIG], 'cuda_initialized': torch.cuda.is_initialized()}


def split_stems(path):
    return [PureWindowsPath(line.strip()).stem for line in path.read_text().splitlines() if line.strip()]


def data_identity(a, hash_images=True):
    verify_split(ROOT / '.e02-split')
    expected = {'train': split_stems(ROOT / '.e02-split/multimodal_train_70.txt'),
                'val': split_stems(ROOT / '.e02-split/multimodal_val_30.txt')}
    result = {}
    for name, path in (('train', a.train_ann), ('val', a.val_ann)):
        doc = json.loads(path.read_bytes())
        images = doc['images']
        stems = [Path(x['file_name']).stem for x in images]
        ids = [x['id'] for x in images]
        if len(stems) != len(expected[name]) or set(stems) != set(expected[name]) or len(set(ids)) != len(ids):
            raise ValueError('Frozen Train1400/H600 image coverage differs: ' + name)
        if sorted(({'id': x['id'], 'name': x['name']} for x in doc['categories']), key=lambda x: x['id']) != [{'id': i, 'name': n} for i, n in enumerate(CLASSES)]:
            raise ValueError('Expected MMD12 zero-based category order')
        idset = set(ids)
        for x in images:
            if Path(x['file_name']).name != x['file_name'] or not (a.images / x['file_name']).is_file():
                raise ValueError('Expected available RGB image basename: ' + x['file_name'])
        for x in doc['annotations']:
            if x['image_id'] not in idset or x['category_id'] not in range(12) or not all(isfinite(v) for v in x['bbox']):
                raise ValueError('Invalid COCO annotation')
        result[name] = {'images': len(images), 'annotations': len(doc['annotations']),
                        'sha256': digest(path), 'stems': expected[name]}
    if set(expected['train']) & set(expected['val']):
        raise ValueError('Train/holdout overlap')
    # Portable content identity: no absolute machine paths and no stale manifest root.
    if hash_images:
        result['rgb_sha256'] = {x['file_name']: digest(a.images / x['file_name'])
            for ann in (a.train_ann, a.val_ann) for x in json.loads(ann.read_bytes())['images']}
    return result


def identity(a, p):
    weight(a.weights)
    return {'protocol': 'mmd-r39-c4-run-v1', 'recipe': p, 'classes': list(CLASSES),
            'training_images': 1400, 'validation_images': 600, 'epochs': 100,
            'data': data_identity(a), 'upstream_commit': COMMIT,
            'source_archive_sha256': ARCHIVE_SHA, 'initialization_sha256': WEIGHT_SHA,
            'training_runtime': {k: a.runtime_record[k] for k in ('torch', 'torchvision', 'dependencies')},
            'source_sha256': {n: digest(ROOT / n) for n in SOURCES}}


def effective_config(a, p, folder=None):
    from engine.core.yaml_utils import load_config
    d = deepcopy(load_config(str(a.src / CONFIG), {}))
    d.pop('__include__', None)
    d.update(num_classes=12, remap_mscoco_category=False, device=a.device, use_amp=True,
             use_ema=True, sync_bn=False, epoches=100, seed=p['seed'],
             output_dir=str(folder or a.run), flat_epoch=p['flat_epoch'], no_aug_epoch=p['no_aug_epoch'])
    d['HGNetv2']['pretrained'] = False
    d['ema'].update(decay=p['ema_decay'], warmups=p['ema_warmups'], start=0)
    d['eval_spatial_size'] = [1024, 1024]
    factor = p['batch_size'] * p['accumulate'] / p['learning_rate_reference_batch']
    d['optimizer']['lr'] *= factor
    for group in d['optimizer']['params']:
        if 'lr' in group:
            group['lr'] *= factor
    for key, ann, batch in (('train_dataloader', a.train_ann, p['batch_size']), ('val_dataloader', a.val_ann, 1)):
        loader = d[key]
        loader.pop('batch_size', None)
        loader.update(total_batch_size=batch, num_workers=p['workers'], persistent_workers=False)
        loader['dataset'].update(img_folder=str(a.images.resolve()), ann_file=str(ann.resolve()))
        for op in loader['dataset']['transforms']['ops']:
            if op['type'] == 'Resize':
                op['size'] = [1024, 1024]
            if op['type'] == 'Mosaic':
                op['output_size'] = 512
    end = p['epochs'] - p['no_aug_epoch']
    d['train_dataloader']['dataset']['transforms']['policy']['epoch'] = [4, p['flat_epoch'], end]
    d['train_dataloader']['collate_fn'].update(base_size=1024, base_size_repeat=None,
        mixup_epochs=[4, p['flat_epoch']], stop_epoch=end, data_vis=False,
        mixup_prob=0.0 if p['batch_size'] == 1 else 0.5)
    assert d['train_dataloader']['collate_fn']['mixup_prob'] == (0.0 if p['batch_size'] == 1 else 0.5)
    d['warmup_iter'] = p['warmup_epochs'] * (1400 // p['batch_size'])
    # Enforce the C4-specific architecture/recipe, including deliberately frozen stem/BN.
    if (d['HGNetv2']['name'] != 'B5' or d['HGNetv2']['freeze_at'] != 0 or not d['HGNetv2']['freeze_norm'] or
            d['DFINETransformer']['activation'] != 'relu' or d['DFINETransformer']['mlp_act'] != 'relu' or
            d['HybridEncoder']['hidden_dim'] != 384 or d['DFINETransformer']['num_layers'] != 6 or
            d['lr_gamma'] != 1 or d['ema']['decay'] != .9999 or d['ema']['warmups'] != 1000):
        raise ValueError('C4 architecture/hyperparameters differ')
    if any(op['type'] == 'Normalize' for key in ('train_dataloader', 'val_dataloader')
           for op in d[key]['dataset']['transforms']['ops']):
        raise ValueError('C4 expects RGB[0,1], not DEIMv2 ImageNet normalization')
    return d


def configuration(a, p, folder=None):
    from engine.core import YAMLConfig
    d = effective_config(a, p, folder)
    # Instantiate from the official file, then replace the fully resolved dictionary.
    # Avoid JSON scientific notation being parsed as a YAML1.1 string (R28 incident).
    cfg = YAMLConfig(str(a.src / CONFIG))
    cfg.yaml_cfg = deepcopy(d)
    for key in list(cfg.__dict__):
        if not key.startswith('_') and key in d:
            setattr(cfg, key, deepcopy(d[key]))
    if folder is not None:
        write_json(folder / 'effective_config.yml', d)
    return cfg


def transfer(model, path):
    import torch
    weight(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    current, matched, skipped = model.state_dict(), {}, []
    for key, target in current.items():
        if key in DERIVED_BUFFERS:
            skipped.append(key)
        elif key not in state:
            raise ValueError('Missing pretrained tensor: ' + key)
        elif CLASS_HEAD.fullmatch(key):
            if state[key].shape[0] != (81 if 'denoising_class_embed' in key else 80):
                raise ValueError('Expected COCO80 classifier: ' + key)
            skipped.append(key)
        elif state[key].shape == target.shape:
            matched[key] = state[key]
        else:
            raise ValueError('Unexpected pretrained shape: ' + key)
    loaded = model.load_state_dict(matched, strict=False)
    if (set(state) != set(current) or set(loaded.missing_keys) != set(skipped) or
            loaded.unexpected_keys or len(skipped) != 17):
        raise ValueError('Expected exactly15 new class tensors and2 regenerated spatial buffers')
    assert_fp32(model.state_dict())
    return {'matched_tensors': len(matched), 'source_tensors': len(state), 'skipped': skipped,
            'parameters': sum(x.numel() for x in model.parameters()),
            'trainable_parameters': sum(x.numel() for x in model.parameters() if x.requires_grad),
            'frozen_parameter_names': [n for n, x in model.named_parameters() if not x.requires_grad]}


def save_checkpoint(path, state):
    import torch
    buffer = io.BytesIO()
    torch.save(state, buffer)
    atomic_write(path, buffer.getvalue())


def build(a, p, cfg, tuning=True):
    import torch
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from r39_runtime import configure_workers
    model = cfg.model.to(a.device)
    migrated = transfer(model, a.weights) if tuning else None
    optimizer = cfg.optimizer
    _ = cfg.lr_scheduler  # Native scheduler seeds optimizer initial_lr, as in BaseSolver.
    schedule = schedule_class(FlatCosineLRScheduler)(optimizer, lr_gamma=cfg.lr_gamma,
        iter_per_epoch=1400 // p['batch_size'], total_epochs=100, warmup_iter=cfg.warmup_iter,
        flat_epochs=p['flat_epoch'], no_aug_epochs=p['no_aug_epoch'])
    scaler = torch.cuda.amp.GradScaler(enabled=a.device.startswith('cuda'))
    objects = {'model': model, 'ema': cfg.ema.to(a.device), 'optimizer': optimizer,
               'lr_scheduler': schedule, 'scaler': scaler}
    cfg.criterion.to(a.device)
    cfg.postprocessor.to(a.device)
    configure_workers(cfg)
    if len(cfg.train_dataloader) != 1400 // p['batch_size'] or len(cfg.val_dataloader.dataset) != 600:
        raise ValueError('Loader counts differ')
    return objects, migrated


def snapshot(objects, ident, epoch, telemetry):
    state = {k: cpu_state(v.state_dict()) for k, v in objects.items()}
    for key in ('model', 'ema', 'optimizer'):
        assert_fp32(state[key], key)
    state.update(identity=ident, last_epoch=epoch, rng=capture_rng(), telemetry=telemetry)
    return state


def load_checkpoint(path, ident=None):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=False)
    if ident is not None and state['identity'] != ident:
        raise ValueError('Resume recipe/data/source identity differs')
    p = state['identity']['recipe']
    expected = recipe(ROOT / 'mmd_r39_c4.json')
    expected.update({key: p[key] for key in ('batch_size', 'accumulate', 'workers')})
    if (p != expected or p['batch_size'] < 1 or 1400 % p['batch_size'] or
            p['batch_size'] * p['accumulate'] != 16 or
            state['identity']['initialization_sha256'] != WEIGHT_SHA or
            state['identity']['source_archive_sha256'] != ARCHIVE_SHA):
        raise ValueError('Checkpoint C4 recipe/initialization/source pin differs')
    epochs = state['last_epoch'] + 1
    iterations = 1400 // p['batch_size']
    if (state['identity']['protocol'] != 'mmd-r39-c4-run-v1' or not 1 <= epochs <= 100 or
            state['lr_scheduler']['last_iter'] != epochs * iterations - 1 or
            not 0 < state['ema']['updates'] <= epochs * ceil(iterations / p['accumulate'])):
        raise ValueError('Checkpoint epoch/scheduler/EMA boundary mismatch')
    for key in ('model', 'ema', 'optimizer'):
        assert_fp32(state[key], key)
    if not state['optimizer']['state'] or not state['scaler'] or 'rng' not in state:
        raise ValueError('Incomplete CUDA training state')
    if max(float(v['step']) for v in state['optimizer']['state'].values()) != state['ema']['updates']:
        raise ValueError('EMA count differs from actually applied optimizer steps')
    return state


def inspection(a):
    path = a.checkpoint or a.run / 'last.pth'
    state = load_checkpoint(path)
    return {'checkpoint': str(path), 'checkpoint_sha256': digest(path),
            'checkpoint_epoch': state['last_epoch'] + 1, 'training_images': 1400,
            'ema_updates': state['ema']['updates'], 'scheduler': state['lr_scheduler'],
            'optimizer_steps_max': max(float(v['step']) for v in state['optimizer']['state'].values()),
            'telemetry': state['telemetry']}


def fit(a):
    import torch
    from engine.misc.dist_utils import setup_seed
    from engine.solver import det_engine
    from r39_runtime import epoch_function
    p = plan(a)
    ident = identity(a, p)
    if not a.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Formal C4 fit requires explicitly selected CUDA')
    torch.cuda.set_device(torch.device(a.device))
    previous = load_checkpoint(a.run / 'last.pth', ident) if a.resume else None
    if previous and previous['last_epoch'] == 99:
        write_json(a.run / 'complete.json', inspection(a))
        return
    if not a.resume:
        a.run.mkdir(parents=True, exist_ok=False)
    setup_seed(p['seed'])
    cfg = configuration(a, p, a.run)
    objects, migrated = build(a, p, cfg, tuning=not a.resume)
    start_epoch, elapsed = 0, 0.
    if previous:
        restore(objects, previous)
        start_epoch, elapsed = previous['last_epoch'] + 1, previous['telemetry']['elapsed_seconds']
    else:
        write_json(a.run / 'provenance.json', {'identity': ident, 'transfer': migrated,
            'paths': {k: str(getattr(a, k).resolve()) for k in ('src', 'archive', 'weights', 'images', 'train_ann', 'val_ann', 'run')},
            'runtime': a.runtime_record, 'lifecycle': 'R11 accumulation; native C4 loss/optimizer/EMA; fixed Final100; no rollback'})
    train_epoch, text = epoch_function(det_engine)
    (a.run / 'epoch_lifecycle_source.py').write_text(text)
    start = perf_counter()
    prior_steps = max(float(x['step']) for x in objects['optimizer'].state.values()) if previous else 0
    del previous
    for epoch in range(start_epoch, 100):
        if a.stop_file and a.stop_file.exists():
            raise SystemExit(75)
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        cfg.train_dataloader.set_epoch(epoch)
        metrics = train_epoch(True, objects['lr_scheduler'], objects['model'], cfg.criterion,
            cfg.train_dataloader, objects['optimizer'], torch.device(a.device), epoch,
            max_norm=cfg.clip_max_norm, print_freq=100, ema=objects['ema'], scaler=objects['scaler'],
            accumulate=p['accumulate'])
        steps = max(float(x['step']) for x in objects['optimizer'].state.values())
        if steps <= prior_steps or not all(isfinite(float(v)) for v in metrics.values()):
            raise ValueError('Epoch has no applied optimizer progress or nonfinite metrics')
        prior_steps = steps
        native = None
        if epoch+1 in p['validation_epochs']:
            native, _ = det_engine.evaluate(objects['ema'].module, cfg.criterion, cfg.postprocessor,
                                            cfg.val_dataloader, cfg.evaluator, torch.device(a.device))
            if not all(isfinite(float(x)) for x in native['coco_eval_bbox']):
                raise ValueError('Nonfinite native diagnostic AP')
        telemetry = {'elapsed_seconds': elapsed + perf_counter() - start, 'epoch_seconds': perf_counter() - t0,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
            'device_total_mib': torch.cuda.get_device_properties(torch.device(a.device)).total_memory / 2**20,
            'train': metrics, 'native': native, 'optimizer_steps_max': steps,
            'optimizer_boundaries_total': (epoch+1)*ceil(len(cfg.train_dataloader)/p['accumulate']),
            'amp_skipped_boundaries_total': (epoch+1)*ceil(len(cfg.train_dataloader)/p['accumulate'])-steps,
            'ema_updates': objects['ema'].updates, 'lr_clock': 'consumed microbatches, applied before each microbatch',
            'lrs': [g['lr'] for g in objects['optimizer'].param_groups]}
        state = snapshot(objects, ident, epoch, telemetry)
        if epoch + 1 in p['save_epochs']:
            save_checkpoint(a.run / f'epoch{epoch+1:03}.pth', state)
        save_checkpoint(a.run / 'last.pth', state)
        del state
        with (a.run / 'epochs.jsonl').open('a') as f:
            f.write(json.dumps({'epoch': epoch+1, **telemetry}, allow_nan=False) + '\n')
        print('R39_C4_EPOCH ' + json.dumps({'epoch': epoch+1, **telemetry}), flush=True)
        if a.stop_after_epoch == epoch+1 or (a.stop_file and a.stop_file.exists()):
            raise SystemExit(75)
    write_json(a.run / 'complete.json', inspection(a))


def native_rows(post, width, height):
    """Native top300 order, clipping only. No sorting, NMS, or score cutoff."""
    if width <= 0 or height <= 0 or not (len(post['boxes']) == len(post['labels']) == len(post['scores']) <= 300):
        raise ValueError('Invalid native size/row count')
    rows = []
    for box, label, score in zip(post['boxes'], post['labels'], post['scores']):
        if len(box) != 4 or int(label) != label:
            raise ValueError('Invalid native label/box dimensions')
        label, score = int(label), float(score)
        if label not in range(12) or not 0 <= score <= 1 or not all(isfinite(float(x)) for x in box):
            raise ValueError('Invalid native candidate')
        x1, y1, x2, y2 = [min(1., max(0., float(v)/d)) for v, d in zip(box, (width, height, width, height))]
        if x2 > x1 and y2 > y1:
            rows.append([label, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1, score])
    return rows


def collect(a):
    import torch
    from PIL import Image
    from torchvision.transforms import functional as F
    from r4b_collect_candidates import save_candidates
    checkpoint = a.checkpoint or a.run / 'last.pth'
    state = load_checkpoint(checkpoint)
    if state['identity']['source_sha256'] != {n: digest(ROOT/n) for n in SOURCES}:
        raise ValueError('Export code differs from training identity; preserve original or audit a specific repair')
    if state['last_epoch'] != 99 and not a.preview:
        raise ValueError('Full export requires fixed Final100 EMA')
    if a.preview and state['last_epoch'] != 1:
        raise ValueError('Preview requires completed resumed epoch2')
    if a.split == 'Test1000' and (a.preview or not a.production or a.test_list is None):
        raise ValueError('Test1000 needs --production and explicit --test-list; preview forbidden')
    p = state['identity']['recipe']
    cfg = configuration(a, p)
    model = cfg.model
    model.load_state_dict(state['ema']['module'], strict=True)
    fingerprint = sha256()
    for key, tensor in model.state_dict().items():
        if not torch.equal(tensor, state['ema']['module'][key]):
            raise ValueError('EMA restore differs: ' + key)
        fingerprint.update(key.encode())
        fingerprint.update(tensor.contiguous().numpy().tobytes())
    model = model.to(a.device).eval()
    postprocessor = cfg.postprocessor.to(a.device)
    if a.split == 'H600':
        ann = json.loads(a.val_ann.read_bytes())
        if digest(a.val_ann) != state['identity']['data']['val']['sha256']:
            raise ValueError('Export H600 annotation hash differs')
        by_stem = {Path(x['file_name']).stem: x for x in ann['images']}
        stems = state['identity']['data']['val']['stems']
        stems = stems[::25] if a.preview else stems
        files = [by_stem[s]['file_name'] for s in stems]
    else:
        files = [s.strip() for s in a.test_list.read_text().splitlines() if s.strip()]
        stems = [Path(s).stem for s in files]
        if len(files) != 1000 or len(set(stems)) != 1000 or any(Path(s).name != s for s in files):
            raise ValueError('Expected1000 unique explicit Test1000 basenames')
    input_hashes = {f: digest(a.images / f) for f in files}
    if a.split == 'H600' and any(input_hashes[f] != state['identity']['data']['rgb_sha256'][f] for f in files):
        raise ValueError('H600 RGB bytes differ from training identity')
    export_identity = {'checkpoint_sha256': digest(checkpoint), 'split': a.split,
        'images': input_hashes, 'preview': a.preview, 'source_sha256': {n: digest(ROOT/n) for n in SOURCES},
        'upstream_commit': COMMIT, 'config_sha256': digest(a.src / CONFIG), 'precision': 'FP32',
        'device': a.device, 'runtime': a.runtime_record}
    done = a.output / 'report.json'
    if a.resume and done.is_file():
        report = json.loads(done.read_bytes())
        if report['export_identity'] != export_identity or digest(a.output / 'candidates.json.gz') != report['candidate_sha256']:
            raise ValueError('Completed export identity differs')
        return {'reused_complete_export': str(a.output), 'candidate_sha256': report['candidate_sha256']}
    a.output.mkdir(parents=True, exist_ok=a.resume)
    index = a.output / 'index.json'
    if index.exists():
        if json.loads(index.read_bytes()) != export_identity:
            raise ValueError('Export resume identity differs; use a new directory')
    else:
        write_json(index, export_identity)
    (a.output / 'shards').mkdir(exist_ok=True)
    values, dimensions, records = {}, {}, []
    start = perf_counter()
    with torch.inference_mode():
        for stem, filename in zip(stems, files):
            path = a.output / 'shards' / (stem + '.json')
            if path.exists():
                entry = json.loads(path.read_bytes())
                content = entry['content']
                if entry['sha256'] != sha256(json.dumps(content, sort_keys=True).encode()).hexdigest():
                    raise ValueError('Corrupt export shard: ' + stem)
            else:
                with Image.open(a.images / filename) as image:
                    width, height = image.size
                    tensor = F.to_tensor(F.resize(image.convert('RGB'), [1024, 1024])).unsqueeze(0).to(a.device)
                raw = model(tensor)
                if raw['pred_logits'].shape != (1, 300, 12) or raw['pred_boxes'].shape != (1, 300, 4):
                    raise ValueError('Native query geometry differs')
                post = postprocessor(raw, torch.tensor([[width, height]], device=a.device))[0]
                post = {k: v.cpu().tolist() for k, v in post.items()}
                content = {'stem': stem, 'filename': filename, 'size_wh': [width, height],
                           'rows': native_rows(post, width, height), 'native_post': post}
                write_json(path, {'content': content, 'sha256': sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()})
            if content['stem'] != stem or content['filename'] != filename:
                raise ValueError('Export shard identity differs')
            dimensions[stem] = content['size_wh']
            values[stem] = [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in content['rows']]
            records.append({'stem': stem, 'image_id': by_stem[stem]['id'] if a.split == 'H600' else len(records)+1})
    cache = a.output / 'candidates.json.gz'
    save_candidates(cache, values)
    if a.split == 'H600':
        write_json(a.output / 'annotations.json', ann)
    write_json(a.output / 'report.json', {'protocol': 'mmd-r39-candidates-v1', 'candidate_family': 'deim',
        'architecture': 'DEIM-D-FINE-X', 'backbone': 'HGNetv2-B5', 'pretraining': 'Objects365->COCO', 'split': a.split,
        'scope': 'holdout' if a.split == 'H600' else 'test', 'images': len(values), 'image_stems': stems,
        'classes': list(CLASSES), 'training_images': 1400, 'checkpoint_epoch': state['last_epoch']+1,
        'checkpoint_sha256': export_identity['checkpoint_sha256'], 'candidate_sha256': digest(cache),
        'checkpoint_selection_bias': False, 'h600_training_overlap': False, 'preview': a.preview,
        'identity': state['identity'], 'export_identity': export_identity, 'loaded_ema_sha256': fingerprint.hexdigest(),
        'dimensions': dimensions, 'records': records, 'elapsed_seconds': perf_counter()-start,
        'candidate_contract': {'version': 'mmd-native-rgb1024-v1', 'model': 'R39-DEIM-D-FINE-X',
            'weights': 'Preview2-EMA' if a.preview else 'Final100-EMA', 'color': 'RGB', 'input_size': [1024, 1024], 'precision': 'FP32',
            'topk': 300, 'nms': False, 'coordinates': 'clipped-original-normalized-cxcywh', 'normalization': 'unit-range'},
        'annotation_sha256': digest(a.output / 'annotations.json') if a.split == 'H600' else None,
        'inference': {'precision': 'FP32', 'loader': 'RGB[0,1]; square1024 bilinear PIL; no normalize',
                      'postprocess': 'official query-class top300; native order; clip; threshold0; no NMS'}})


def native_score(a):
    """CPU score from export only: no checkpoint/source/images required."""
    import torch
    from faster_coco_eval import COCO, COCOeval_faster
    from r11_candidate_eval import _read_rows
    report = json.loads((a.output / 'report.json').read_bytes())
    if report['split'] != 'H600' or report['candidate_sha256'] != digest(a.output / 'candidates.json.gz'):
        raise ValueError('Expected intact H600 export')
    if digest(a.output / 'annotations.json') != report['annotation_sha256']:
        raise ValueError('Export annotation identity differs')
    bank = _read_rows(a.output / 'candidates.json.gz')
    if set(bank) != set(report['image_stems']):
        raise ValueError('Candidate coverage differs')
    coco = COCO(str(a.output / 'annotations.json'))
    results = {'checkpoint_sha256': report['checkpoint_sha256'], 'candidate_sha256': report['candidate_sha256'],
               'images': report['images'], 'preview': report['preview'], 'checkpoint_epoch': report['checkpoint_epoch']}
    for kind in ('native', 'converted'):
        rows = []
        for record in report['records']:
            stem, iid = record['stem'], record['image_id']
            w, h = report['dimensions'][stem]
            if kind == 'native':
                entry = json.loads((a.output / 'shards' / (stem + '.json')).read_bytes())
                if entry['sha256'] != sha256(json.dumps(entry['content'], sort_keys=True).encode()).hexdigest():
                    raise ValueError('Native shard digest differs')
                post = entry['content']['native_post']
                predictions = zip(post['boxes'], post['labels'], post['scores'])
            else:
                predictions = (([b.xyxy[0]*w, b.xyxy[1]*h, b.xyxy[2]*w, b.xyxy[3]*h], b.category, b.confidence) for b in bank[stem])
            for box, label, score in predictions:
                rows.append({'image_id': iid, 'category_id': int(label), 'score': float(score),
                             'bbox': [box[0], box[1], box[2]-box[0], box[3]-box[1]]})
        if rows:
            detected = coco.loadRes(rows)
        else:
            detected = COCO()
            detected.dataset = {'images': coco.dataset['images'], 'categories': coco.dataset['categories'], 'annotations': []}
            detected.createIndex()
        evaluator = COCOeval_faster(coco, detected, 'bbox')
        evaluator.params.imgIds = [x['image_id'] for x in report['records']]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        results[kind] = evaluator.stats.tolist()
    results['conversion_ap_delta'] = results['converted'][0] - results['native'][0]
    results['cuda_initialized'] = torch.cuda.is_initialized()
    write_json(a.output / 'native-score.json', results)
    return results


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare_data', 'prepare', 'check_loader', 'memory_probe', 'fit', 'inspect', 'collect', 'native_score'))
    p.add_argument('--config', type=Path, default=ROOT / 'mmd_r39_c4.json')
    p.add_argument('--src', type=Path, default=ROOT / 'runs/ops/r39-assets/DEIM')
    p.add_argument('--archive', type=Path, default=ROOT / f'runs/ops/r39-assets/DEIM-{COMMIT}.zip')
    p.add_argument('--weights', type=Path, default=ROOT / 'weights/pretrained/r39/deim_dfine_hgnetv2_x_obj2coco_24e.pth')
    p.add_argument('--images', type=Path, default=ROOT / 'datasets/Train2000/visible')
    p.add_argument('--train-ann', type=Path, default=ROOT / 'runs/data/mmd-r11-coco/train.json')
    p.add_argument('--val-ann', type=Path, default=ROOT / 'runs/data/mmd-r11-coco/val.json')
    p.add_argument('--dataset', type=Path, default=ROOT / 'datasets/Train2000')
    p.add_argument('--data-root', type=Path, default=ROOT / 'runs/data/mmd-r11-coco')
    p.add_argument('--run', type=Path, default=ROOT / 'runs/rgbdt/mmd-r39-c4-1024')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--accumulate', type=int, default=16)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-epoch', type=int, choices=(1, 2))
    p.add_argument('--stop-file', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--preview', action='store_true')
    p.add_argument('--split', choices=('H600', 'Test1000'), default='H600')
    p.add_argument('--production', action='store_true')
    p.add_argument('--test-list', type=Path)
    p.add_argument('--probe-images', type=int, default=128)
    a = p.parse_args()
    if a.mode in ('prepare', 'check_loader', 'memory_probe', 'collect', 'native_score') and a.output is None:
        p.error('This mode requires --output NEW_DIR (or --resume for partial collect)')
    return a


def main():
    a = parse()
    if a.mode in ('prepare_data', 'inspect', 'native_score', 'prepare', 'check_loader'):
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        a.device = 'cpu'
    if a.mode == 'prepare_data':
        from r11_deim import prepare
        return prepare(a)
    if a.mode == 'inspect':
        result = inspection(a)
    elif a.mode == 'native_score':
        result = native_score(a)
    else:
        a.runtime_record = runtime(a)
        if a.mode in ('prepare', 'check_loader', 'memory_probe'):
            from r39_checks import prepare, check_loader, memory_probe
            result = {'prepare': prepare, 'check_loader': check_loader, 'memory_probe': memory_probe}[a.mode](a)
        else:
            result = (fit if a.mode == 'fit' else collect)(a)
    if result is not None:
        print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
