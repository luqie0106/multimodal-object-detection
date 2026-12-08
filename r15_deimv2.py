"""Pinned official DEIMv2-L, frozen Train1400/H600 and resumable final100 EMA.

No download, installation or CUDA action on import. Setup/deployment is external.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import io
import json
from math import ceil, isfinite
from pathlib import Path
import re
import sys
from time import perf_counter
from zipfile import ZipFile

from e05_competition_eval import CLASSES
from r11_deim import ROOT, CLASS_HEAD, DERIVED_BUFFERS, prepared, write_json
from r11_deim_runtime import (assert_fp32, capture_rng, cpu_state, epoch_function,
                             restore_rng, tracked_schedule)
from r4b_collect_candidates import digest, save_candidates
from train_bt import atomic_write

COMMIT = 'f005f50ce565e63f6c298feccb51901a98c3d035'
ARCHIVE_SHA256 = 'cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e'
REVISION = ROOT / 'mmd_r15_deimv2_revision.json'
# Observed live-EMA vs reloaded-checkpoint delta: Final100 1.9e-4, Best87 3.3e-5; a reloaded train-style
# det_engine.evaluate equals the export AP exactly (runs/ops/r15-fix/diag-full-*.json).
CHECKPOINT_AP_SANITY_BOUND = 2e-3
ALIASES = {'decoder.up': 'decoder.decoder.up', 'decoder.reg_scale': 'decoder.decoder.reg_scale'}


def plan(a):
    p = json.loads(a.config.read_bytes())
    if (p['schema'] != 'mmd-r15-deimv2-v1' or p['commit'] != COMMIT or
            p['source_archive_sha256'] != ARCHIVE_SHA256 or p['epochs'] != 100 or
            p['training_images'] != 1400 or p['validation_images'] != 600 or
            p['imgsz'] != 1024 or p['save_epochs'] != [25, 50, 75, 100] or
            (p['batch_size'], p['accumulate']) not in ((2, 8), (1, 16)) or not p['amp']):
        raise ValueError('Expected pinned DEIMv2-L1024 Train1400 final100 recipe')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', a.name):
        raise ValueError('Run name must be a single safe directory name')
    return p


def verify_source(p):
    root, archive = ROOT / p['source_root'], ROOT / p['source_archive']
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError('Official DEIMv2 source archive SHA256 differs')
    prefix = 'DEIMv2-' + COMMIT + '/'
    with ZipFile(archive) as z:
        files = [v for v in z.infolist() if not v.is_dir()]
        if not files:
            raise ValueError('Empty source archive')
        for v in files:
            if not v.filename.startswith(prefix) or '..' in v.filename.split('/') or '\\' in v.filename:
                raise ValueError('Unexpected source archive path')
            path = root / v.filename[len(prefix):]
            if not path.is_file() or path.read_bytes() != z.read(v):
                raise ValueError('Deployed official source differs: ' + str(path))
    return root


def runtime(p):
    root = verify_source(p)
    sys.path.insert(0, str(root.resolve()))
    import engine
    import torch
    import torchvision
    from importlib.metadata import version
    if Path(engine.__file__).resolve() != (root / 'engine/__init__.py').resolve():
        raise ValueError('A different engine package was imported')
    versions = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                'transformers': version('transformers')}
    if versions != p['runtime']:
        raise ValueError('DEIMv2 runtime version contract differs: ' + str(versions))
    from r12_deim_transforms import install
    install()


def identity(a, p):
    data = ROOT / p['data_root']
    prepared(data)
    weight = ROOT / p['initialization']['path']
    if weight.stat().st_size != p['initialization']['bytes'] or digest(weight) != p['initialization']['sha256']:
        raise ValueError('Official DEIMv2 initialization differs')
    return {'protocol': 'mmd-r15-deimv2-run-v1', 'run': a.name, 'recipe': p,
            'recipe_sha256': digest(a.config), 'data_manifest_sha256': digest(data / 'manifest.json'),
            'source_sha256': {n: run_source_digest(n) for n in
                ('r15_deimv2.py', 'r11_deim.py', 'r11_deim_runtime.py', 'r12_deim_transforms.py')}}


def run_source_digest(name):
    """Source identity of the training run.

    The single explicitly authorized revision of r15_deimv2.py (native-score contract only, see
    mmd_r15_deimv2_revision.json) reports the training-time hash, so the original checkpoint identity stays
    valid and unmodified. Any other content of any file is its own identity; there is no generic exemption.
    """
    current = digest(ROOT / name)
    if name == 'r15_deimv2.py' and REVISION.is_file():
        record = json.loads(REVISION.read_bytes())
        entry = record['files'][name] if record.get('schema') == 'mmd-r15-deimv2-revision-v1' else None
        if entry and current == entry['new_sha256']:
            return entry['old_sha256']
    return current


def configuration(p, run, write=False):
    from engine.core import YAMLConfig
    from engine.core.yaml_utils import load_config
    # Explicit fresh dict avoids upstream's shared load_config default.
    d = deepcopy(load_config(str(ROOT / p['source_root'] / p['upstream_config']), {}))
    d.pop('__include__', None)
    data = prepared(ROOT / p['data_root'])
    d.update(num_classes=12, remap_mscoco_category=False, device='cuda', use_amp=True,
             use_ema=True, sync_bn=False, output_dir=str(run), epoches=p['epochs'], seed=p['seed'],
             flat_epoch=p['flat_epoch'], no_aug_epoch=p['no_aug_epoch'], print_freq=100)
    d['DINOv3STAs'].update(weights_path=None, finetune=True)
    d['HGNetv2']['pretrained'] = False
    d['eval_spatial_size'] = [p['imgsz']] * 2
    d['ema'].update(decay=p['ema_decay'], warmups=p['ema_warmups'], start=0)
    scale = p['batch_size'] * p['accumulate'] / p['learning_rate_reference_batch']
    d['optimizer']['lr'] *= scale
    for group in d['optimizer']['params']:
        if 'lr' in group:
            group['lr'] *= scale
    for key, split in (('train_dataloader', 'train'), ('val_dataloader', 'val')):
        loader = d[key]
        loader.pop('batch_size', None)
        loader.update(total_batch_size=p['batch_size'] if split == 'train' else 1,
                      num_workers=p['workers'], persistent_workers=False)
        loader['dataset'].update(img_folder=str(Path(data['dataset']) / 'visible'),
            ann_file=str((ROOT / p['data_root'] / (split + '.json')).resolve()))
        for op in loader['dataset']['transforms']['ops']:
            if op['type'] == 'Resize':
                op['size'] = [p['imgsz']] * 2
            if op['type'] == 'Mosaic':
                op['output_size'] = p['imgsz'] // 2
    end = p['epochs'] - p['no_aug_epoch']
    d['train_dataloader']['dataset']['transforms']['policy']['epoch'] = [4, p['flat_epoch'], end]
    d['train_dataloader']['collate_fn'].update(base_size=p['imgsz'], base_size_repeat=None,
        mixup_epochs=[4, p['flat_epoch']], copyblend_epochs=[4, end], stop_epoch=end,
        data_vis=False, vis_save=str(run / 'augmentation-vis'))
    d['DEIMCriterion']['matcher']['matcher_change_epoch'] = p['matcher_change_epoch']
    d['warmup_iter'] = p['warmup_epochs'] * (p['training_images'] // p['batch_size'])
    path = run / 'effective_config.yml'
    if path.exists():
        if json.loads(path.read_bytes()) != d:
            raise ValueError('Effective DEIMv2 configuration changed')
    elif write:
        write_json(path, d)
    else:
        raise FileNotFoundError(path)
    return YAMLConfig(str(path))


def transfer(model, path):
    from safetensors import safe_open
    from safetensors.torch import load_file
    state = load_file(str(path), device='cpu')
    with safe_open(str(path), framework='pt', device='cpu') as f:
        if f.metadata() != ALIASES:
            raise ValueError('Official shared-tensor metadata differs')
    for alias, original in ALIASES.items():
        if alias in state or original not in state:
            raise ValueError('Unexpected shared tensor layout')
        state[alias] = state[original]
    matched, skipped = {}, []
    for key, target in model.state_dict().items():
        if key in DERIVED_BUFFERS:
            skipped.append(key)
        elif key not in state:
            raise ValueError('Pretrained tensor absent: ' + key)
        elif state[key].shape == target.shape:
            matched[key] = state[key]
        elif CLASS_HEAD.fullmatch(key):
            expected = 81 if 'denoising_class_embed' in key else 80
            if state[key].shape[0] != expected:
                raise ValueError('Not an official COCO head: ' + key)
            skipped.append(key)
        else:
            raise ValueError('Pretrained non-class shape differs: ' + key)
    extra = set(state) - set(model.state_dict())
    result = model.load_state_dict(matched, strict=False)
    if extra or set(result.missing_keys) != set(skipped) or result.unexpected_keys or len(skipped) != 13:
        raise ValueError('Unexpected transfer omissions or extra tensors')
    assert_fp32(model.state_dict())
    verify_qkv_masks(model.state_dict())
    return {'matched_tensors': len(matched), 'skipped': skipped, 'restored_aliases': ALIASES}


def stop(a):
    if a.stop_file and a.stop_file.is_file():
        raise SystemExit(75)


def verify_qkv_masks(state, expected=None):
    import torch
    masks = {k: v for k, v in state.items() if k.startswith('backbone.dinov3.blocks.') and k.endswith('.attn.qkv.bias_mask')}
    if len(masks) != 12 or any(tuple(v.shape) != (1152,) for v in masks.values()):
        raise ValueError('DINOv3 qkv mask coverage/shape differs')
    assert_fp32(masks, 'qkv_masks')  # No NaN exception: only derived anchors have one.
    if expected is not None:
        for key, value in masks.items():
            if key not in expected or not torch.equal(value.detach().cpu(), expected[key].detach().cpu()):
                raise ValueError('Restored DINOv3 qkv mask differs: ' + key)
    return len(masks)


def load_checkpoint(path, ident, p):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['r15_identity'] != ident:
        raise ValueError('Checkpoint recipe/data/source identity differs')
    epochs = ck['last_epoch'] + 1
    iterations = p['training_images'] // p['batch_size']
    if not 1 <= epochs <= p['epochs'] or ck['lr_scheduler']['last_iter'] != epochs * iterations - 1:
        raise ValueError('Unexpected checkpoint epoch/scheduler position')
    for key in ('model', 'ema', 'optimizer'):
        assert_fp32(ck[key], key)
    verify_qkv_masks(ck['model'])
    verify_qkv_masks(ck['ema']['module'])
    if not ck['scaler'] or not ck['optimizer']['state'] or 'rng' not in ck:
        raise ValueError('Incomplete checkpoint restore state')
    if ck['ema']['updates'] != epochs * ceil(iterations / p['accumulate']):
        raise ValueError('EMA boundary count differs')
    steps = max(float(v['step']) for v in ck['optimizer']['state'].values())
    if steps <= 0:
        raise ValueError('No applied optimizer steps')
    return ck


def inspect(a):
    p = plan(a)
    verify_source(p)
    run = ROOT / 'runs/rgbdt' / a.name
    ck = load_checkpoint(run / 'last.pth', identity(a, p), p)
    result = {'completed_epochs': ck['last_epoch'] + 1, 'checkpoint_sha256': digest(run / 'last.pth'),
              'ema_updates': ck['ema']['updates'], 'last_iter': ck['lr_scheduler']['last_iter'],
              'best': ck['r15_best'], 'telemetry': ck['r15_telemetry'],
              'peak_reserved_mib': ck['r15_telemetry']['peak_reserved_mib'],
              'device_total_mib': ck['r15_telemetry']['device_total_mib'],
              'epoch_seconds': ck['r15_telemetry']['epoch_seconds'],
              'optimizer_steps_max': max(float(v['step']) for v in ck['optimizer']['state'].values()),
              'lrs': [g['lr'] for g in ck['optimizer']['param_groups']]}
    write_json(run / 'inspection.json', result)
    return result


def prepare(a):
    p = plan(a)
    runtime(p)
    ident = identity(a, p)
    run = ROOT / 'runs/ops/r15-deimv2-preflight' / a.name
    run.mkdir(parents=True, exist_ok=True)
    cfg = configuration(p, run, write=True)
    result = {'identity': ident, 'transfer': transfer(cfg.model, ROOT / p['initialization']['path']),
              'parameters': sum(v.numel() for v in cfg.model.parameters()), 'cuda_smoke': 'not_run'}
    write_json(run / 'preflight.json', result)
    return result


class CheckedLoader:
    def __init__(self, loader, args):
        self.loader, self.args = loader, args

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for sample in self.loader:
            stop(self.args)
            yield sample


class ProbeLoader(CheckedLoader):
    """Observe the real augmented batches without retaining image tensors."""
    def __init__(self, loader, args, rows):
        super().__init__(loader, args)
        self.rows = rows

    def __iter__(self):
        import torch
        for images, targets in super().__iter__():
            shape = list(images.shape)
            if shape != [self.loader.batch_size, 3, 1024, 1024] or not torch.isfinite(images).all():
                raise ValueError('Probe image shape/values differ')
            kinds = []
            for target in targets:
                weights = target.get('mixup')
                kinds.append('none' if weights is None else
                    ('copyblend' if (weights == 1).any().item() else 'mixup'))
            row = {'batch': len(self.rows), 'shape': shape, 'dtype': str(images.dtype),
                   'targets': [len(t['labels']) for t in targets],
                   'source_image_ids': [t['image_id'].reshape(-1).tolist() for t in targets],
                   'mosaic_samples': sum(t['image_id'].numel() > 1 for t in targets),
                   'blend_kinds': kinds}
            self.rows.append(row)
            yield images, targets
            torch.cuda.synchronize()
            row['free_mib_after_step'] = torch.cuda.mem_get_info()[0] / 2**20


class ProbeSchedule:
    def __init__(self, scheduler, epoch, full_count, probe_count):
        self.scheduler, self.offset = scheduler, epoch * (full_count - probe_count)

    def step(self, current_iter, optimizer):
        return self.scheduler.step(current_iter + self.offset, optimizer)


def memory_probe(a):
    """Disposable process:128 source images per phase plus one EMA forward."""
    p = plan(a)
    if a.resume or a.interrupt_after_epoch:
        raise ValueError('Memory probe never resumes or writes formal training state')
    runtime(p)
    import gc
    import torch
    from engine.solver._solver import BaseSolver
    from engine.solver import det_engine
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.misc import dist_utils
    from r12_deim_transforms import configure_workers
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    output = a.output.resolve()
    if output.is_relative_to((ROOT / 'runs/rgbdt').resolve()):
        raise ValueError('Memory probe output must be outside formal training runs')
    ident = identity(a, p)
    output.mkdir(parents=True, exist_ok=False)
    batches = 128 // p['batch_size']  # Allow initial AMP overflow skips; require two applied updates.
    report = {'protocol': 'mmd-r15-deimv2-memory-probe-v1', 'identity': ident,
              'admitted': False, 'passed': False, 'batches_per_phase': batches, 'phases': [],
              'limitations': 'Bounded stochastic augmentation coverage; not a worst-case memory proof',
              'formal_state_modified': False}
    train_epoch, _ = epoch_function(det_engine)
    phase = None
    try:
        for epoch in (4, p['flat_epoch'], p['epochs'] - p['no_aug_epoch']):
            stop(a)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            phase = {'epoch_index': epoch, 'batches': [], 'completed': False}
            report['phases'].append(phase)
            dist_utils.setup_seed(p['seed'] + epoch)
            folder = output / f'phase{epoch:03}'
            folder.mkdir()
            cfg = configuration(p, folder, write=True)
            cfg.tuning, cfg.resume = str(ROOT / p['initialization']['path']), None

            class Solver(BaseSolver):
                def load_tuning_state(self, path):
                    self.transfer_record = transfer(self.model, path)

            solver = Solver(cfg)
            solver.train()
            configure_workers(cfg)
            base = solver.train_dataloader
            # Highest original non-crowd annotation counts, then native augmentation.
            counts = {image_id: sum(not ann.get('iscrowd', 0) for ann in base.dataset.coco.imgToAnns.get(image_id, []))
                      for image_id in base.dataset.ids}
            indices = sorted(range(len(base.dataset)), key=lambda i: (-counts[base.dataset.ids[i]], base.dataset.ids[i]))[:batches*p['batch_size']]
            loader = type(base)(base.dataset, batch_size=base.batch_size, sampler=indices,
                num_workers=base.num_workers, collate_fn=base.collate_fn, drop_last=base.drop_last,
                pin_memory=base.pin_memory, worker_init_fn=base.worker_init_fn, persistent_workers=False)
            loader.set_epoch(epoch)
            phase['selected_source_images'] = [
                {'image_id': base.dataset.ids[i], 'annotation_count': counts[base.dataset.ids[i]]} for i in indices]
            schedule = FlatCosineLRScheduler(solver.optimizer, cfg.lr_gamma, len(base),
                total_epochs=p['epochs'], warmup_iter=cfg.warmup_iter,
                flat_epochs=p['flat_epoch'], no_aug_epochs=p['no_aug_epoch'])
            schedule.step(epoch * len(base), solver.optimizer)
            observed = ProbeLoader(loader, a, phase['batches'])

            def observe_output(module, inputs, result):
                row = phase['batches'][-1]
                row['pred_logits_shape'] = list(result['pred_logits'].shape)
                row['pred_boxes_shape'] = list(result['pred_boxes'].shape)
                row['dn_num_split'] = list(result.get('dn_meta', {}).get('dn_num_split', []))

            hook = solver.model.register_forward_hook(observe_output)
            start = perf_counter()
            try:
                metrics = train_epoch(True, ProbeSchedule(schedule, epoch, len(base), len(loader)),
                    solver.model, solver.criterion, observed, solver.optimizer, solver.device, epoch,
                    max_norm=cfg.clip_max_norm, print_freq=16, ema=solver.ema, scaler=solver.scaler,
                    accumulate=p['accumulate'], boundary=lambda: stop(a))
            finally:
                hook.remove()
            if not all(isfinite(float(v)) for v in metrics.values()):
                raise ValueError('Nonfinite probe metrics')
            steps = max(float(v['step']) for v in solver.optimizer.state.values())
            expected_steps = ceil(batches / p['accumulate'])
            phase.update(optimizer_steps_max=steps, ema_updates=solver.ema.updates,
                         optimizer_boundaries=expected_steps, scaler=solver.scaler.state_dict())
            if steps < 2 or solver.ema.updates != expected_steps:
                raise ValueError('Probe needs two applied optimizer steps and matching EMA boundaries')
            assert_fp32(solver.model.state_dict())
            assert_fp32(solver.ema.module.state_dict())
            assert_fp32(solver.optimizer.state_dict())
            verify_qkv_masks(solver.model.state_dict())
            verify_qkv_masks(solver.ema.module.state_dict())
            # One real official val batch verifies FP32 EMA inference and width,height.
            for samples, targets in CheckedLoader(solver.val_dataloader, a):
                image_id = int(targets[0]['image_id'].item())
                image = solver.val_dataloader.dataset.coco.imgs[image_id]
                sizes = torch.stack([t['orig_size'] for t in targets])
                if sizes.tolist() != [[image['width'], image['height']]]:
                    raise ValueError('Official loader orig_size is not width,height')
                with torch.inference_mode():
                    raw = solver.ema.module(samples.cuda())
                    post = solver.postprocessor(raw, sizes.cuda())[0]
                    if not all(torch.isfinite(v).all() for v in post.values()):
                        raise ValueError('Nonfinite probe EMA/postprocessor output')
                phase['ema_inference'] = {'input_shape': list(samples.shape), 'orig_size_wh': sizes.tolist(),
                                          'boxes_shape': list(post['boxes'].shape)}
                break
            torch.cuda.synchronize()
            total = torch.cuda.get_device_properties(0).total_memory / 2**20
            peak = torch.cuda.max_memory_reserved() / 2**20
            phase.update(completed=True, optimizer_steps_max=steps, ema_updates=solver.ema.updates,
                scaler=solver.scaler.state_dict(), metrics=metrics, seconds=perf_counter()-start,
                peak_reserved_mib=peak, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                device_total_mib=total, minimum_observed_free_mib=min(
                    [b['free_mib_after_step'] for b in phase['batches']] + [torch.cuda.mem_get_info()[0]/2**20]))
            phase['memory_passed'] = min(total-peak, phase['minimum_observed_free_mib']) >= p['minimum_free_mib']
            phase['coverage'] = {'mosaic_samples': sum(b['mosaic_samples'] for b in phase['batches']),
                **{kind: sum(b['blend_kinds'].count(kind) for b in phase['batches']) for kind in ('mixup', 'copyblend')}}
            write_json(output / 'memory-probe.json', report)
            if not phase['memory_passed']:
                raise RuntimeError('Probe memory reserve below512MiB; no model/resolution fallback')
            del solver, cfg, base, loader, observed, schedule, samples, targets, sizes, raw, post
            gc.collect()
        first, middle, last = report['phases']
        report['coverage_passed'] = (first['coverage']['mosaic_samples'] > 0 and first['coverage']['mixup'] > 0
            and middle['coverage']['copyblend'] > 0 and not any(last['coverage'].values()))
        if not report['coverage_passed']:
            raise RuntimeError('Bounded probe missed required real augmentation coverage; admission not established')
        report['admitted'] = True
        report['passed'] = True
        write_json(output / 'memory-probe.json', report)
        return report
    except BaseException as error:
        report['error'] = {'type': type(error).__name__, 'message': str(error)}
        if phase is not None:
            phase['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
            phase['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        write_json(output / 'memory-probe.json', report)
        raise


def save_checkpoint(path, state):
    import torch
    buffer = io.BytesIO()
    torch.save(state, buffer)
    atomic_write(path, buffer.getvalue())


def fit(a):
    p = plan(a)
    runtime(p)
    import torch
    from engine.solver._solver import BaseSolver
    from engine.solver import det_engine
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.misc import dist_utils
    from r12_deim_transforms import configure_workers
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    ident = identity(a, p)
    run = ROOT / 'runs/rgbdt' / a.name
    previous = load_checkpoint(run / 'last.pth', ident, p) if a.resume else None
    if previous and previous['last_epoch'] + 1 == p['epochs']:
        write_json(run / 'complete.json', inspect(a))
        return
    if previous and a.interrupt_after_epoch and a.interrupt_after_epoch <= previous['last_epoch'] + 1:
        inspect(a)
        raise SystemExit(75)
    if not a.resume:
        run.mkdir(parents=True, exist_ok=False)
    cfg = configuration(p, run, write=True)
    dist_utils.setup_seed(p['seed'])
    cfg.tuning = None if previous else str(ROOT / p['initialization']['path'])
    cfg.resume = None

    class Solver(BaseSolver):
        def load_tuning_state(self, path):
            self.transfer_record = transfer(self.model, path)

    solver = Solver(cfg)
    solver.train()
    configure_workers(cfg)
    count = len(solver.train_dataloader)
    if count != p['training_images'] // p['batch_size'] or len(solver.val_dataloader.dataset) != 600:
        raise ValueError('Loader sample count differs')
    schedule = tracked_schedule(FlatCosineLRScheduler)
    solver.lr_scheduler = schedule(solver.optimizer, lr_gamma=cfg.lr_gamma, iter_per_epoch=count,
        total_epochs=p['epochs'], warmup_iter=cfg.warmup_iter,
        flat_epochs=p['flat_epoch'], no_aug_epochs=p['no_aug_epoch'])
    best, elapsed = {'epoch': 0, 'native_coco_ap': -1.0}, 0.0
    if previous:
        solver.load_state_dict(previous)
        verify_qkv_masks(solver.model.state_dict(), previous['model'])
        verify_qkv_masks(solver.ema.module.state_dict(), previous['ema']['module'])
        if (solver.last_epoch != previous['last_epoch'] or solver.ema.updates != previous['ema']['updates'] or
                solver.scaler.state_dict() != previous['scaler'] or
                solver.lr_scheduler.last_iter != previous['lr_scheduler']['last_iter'] or
                [g['lr'] for g in solver.optimizer.param_groups] != [g['lr'] for g in previous['optimizer']['param_groups']]):
            raise ValueError('Resume failed to restore epoch/EMA/scaler/scheduler/LRs')
        best, elapsed = previous['r15_best'], previous['r15_telemetry']['elapsed_seconds']
        restore_rng(previous['rng'])
    else:
        write_json(run / 'provenance.json', {'identity': ident, 'transfer': solver.transfer_record,
            'lifecycle': 'official model/loss/epoch; final100; no rollback; separate H600-selected best EMA'})
    train_epoch, patched = epoch_function(det_engine)
    (run / 'epoch_lifecycle_source.py').write_text(patched, encoding='utf-8')
    start = perf_counter()
    prior_steps = max(float(v['step']) for v in previous['optimizer']['state'].values()) if previous else 0
    del previous
    for epoch in range(solver.last_epoch + 1, p['epochs']):
        stop(a)
        torch.cuda.reset_peak_memory_stats()
        epoch_start = perf_counter()
        solver.train_dataloader.set_epoch(epoch)
        metrics = train_epoch(True, solver.lr_scheduler, solver.model, solver.criterion,
            solver.train_dataloader, solver.optimizer, solver.device, epoch,
            max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=solver.ema, scaler=solver.scaler,
            lr_warmup_scheduler=solver.lr_warmup_scheduler, writer=solver.writer,
            accumulate=p['accumulate'], boundary=lambda: None)
        if not all(isfinite(float(v)) for v in metrics.values()):
            raise ValueError('Nonfinite train metrics')
        native, _ = det_engine.evaluate(solver.ema.module, solver.criterion, solver.postprocessor,
            solver.val_dataloader, solver.evaluator, solver.device)
        ap = float(native['coco_eval_bbox'][0])
        if not isfinite(ap):
            raise ValueError('Nonfinite native AP')
        improved = ap > best['native_coco_ap']
        if improved:
            best = {'epoch': epoch + 1, 'native_coco_ap': ap}
        solver.last_epoch = epoch
        state = cpu_state(solver.state_dict())
        for key in ('model', 'ema', 'optimizer'):
            assert_fp32(state[key], key)
        steps = max(float(v['step']) for v in state['optimizer']['state'].values())
        if steps <= prior_steps:
            raise ValueError('Optimizer failed to advance over a full epoch')
        prior_steps = steps
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        peak = torch.cuda.max_memory_reserved() / 2**20
        telemetry = {'elapsed_seconds': elapsed + perf_counter() - start,
            'epoch_seconds': perf_counter() - epoch_start, 'peak_reserved_mib': peak,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'device_total_mib': total, 'reserved_headroom_mib': total - peak,
            'free_mib_at_epoch_end': torch.cuda.mem_get_info()[0] / 2**20,
            'train': metrics, 'native': native}
        state.update(r15_identity=ident, rng=capture_rng(), r15_best=best, r15_telemetry=telemetry)
        if improved:
            save_checkpoint(run / 'best.pth', state)
        if epoch + 1 in p['save_epochs']:
            save_checkpoint(run / f'epoch{epoch+1:03}.pth', state)
        # Publish the resumable epoch only after its retained artifacts are durable.
        save_checkpoint(run / 'last.pth', state)
        del state
        with (run / 'epochs.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'epoch': epoch + 1, 'best': best, **telemetry}, allow_nan=False) + '\n')
        print('R15_DEIMV2_EPOCH ' + json.dumps({'epoch': epoch+1, 'native_ap': ap, 'peak_reserved_mib': peak}), flush=True)
        if a.interrupt_after_epoch == epoch + 1:
            inspect(a)
            raise SystemExit(75)
        if a.stop_file and a.stop_file.is_file():
            inspect(a)
            raise SystemExit(75)
    write_json(run / 'complete.json', inspect(a))


def collect(a):
    p = plan(a)
    runtime(p)
    import torch
    from r7_rtdetr import candidate_box
    from r12_deim_transforms import configure_workers
    run = ROOT / 'runs/rgbdt' / a.name
    ident = identity(a, p)
    latest = load_checkpoint(run / 'last.pth', ident, p)
    if not a.preview and latest['last_epoch'] + 1 != p['epochs']:
        raise ValueError('Full collection requires final100 completion')
    if a.preview and latest['last_epoch'] + 1 != 2:
        raise ValueError('Preview requires resumed full epoch2')
    path = run / ('last.pth' if a.weights == 'final' else 'best.pth')
    ck = latest if a.weights == 'final' else load_checkpoint(path, ident, p)
    if a.weights == 'best' and ck['last_epoch'] + 1 != latest['r15_best']['epoch']:
        raise ValueError('Best checkpoint and final selection record differ')
    cfg = configuration(p, run)
    model = cfg.model
    model.load_state_dict(ck['ema']['module'], strict=True)
    verify_qkv_masks(model.state_dict(), ck['ema']['module'])
    fingerprint = sha256()
    for key, value in model.state_dict().items():
        if not torch.equal(value, ck['ema']['module'][key]):
            raise ValueError('Loaded EMA differs: ' + key)
        fingerprint.update(key.encode())
        fingerprint.update(value.contiguous().numpy().tobytes())
    model = model.cuda().eval()
    configure_workers(cfg)
    data = prepared(ROOT / p['data_root'])
    stems = data['stems']['val'][::25] if a.preview else data['stems']['val']
    wanted = set(stems)
    annotation = json.loads((ROOT / p['data_root'] / 'val.json').read_bytes())
    images = {v['id']: v for v in annotation['images']}
    a.output.mkdir(parents=True, exist_ok=False)
    values, posts, dimensions, records = {}, {}, {}, []
    with torch.inference_mode():
        for samples, targets in CheckedLoader(cfg.val_dataloader, a):
            image_id = int(targets[0]['image_id'].item())
            image = images[image_id]
            stem = Path(image['file_name']).stem
            if stem not in wanted:
                continue
            w, h = image['width'], image['height']
            raw = model(samples.cuda())
            if raw['pred_logits'].shape != (1, 300, 12) or raw['pred_boxes'].shape != (1, 300, 4):
                raise ValueError('Unexpected native query geometry')
            size = torch.stack([t['orig_size'] for t in targets]).cuda()
            if size.tolist() != [[w, h]]:
                raise ValueError('Official loader orig_size is not width,height')
            post = cpu_state(cfg.postprocessor(raw, size)[0])
            if not all(torch.isfinite(v).all() for v in post.values()):
                raise ValueError('Nonfinite native prediction')
            posts[image_id] = post
            rows = []
            for box, label, score in zip(post['boxes'].tolist(), post['labels'].tolist(), post['scores'].tolist()):
                row = candidate_box(label, (box[0]/w, box[1]/h, box[2]/w, box[3]/h), score)
                if row is not None:
                    rows.append(row)
            values[stem] = rows
            dimensions[stem] = [w, h]
            records.append({'stem': stem, 'image_id': image_id})
    if set(values) != wanted:
        raise ValueError('Export image coverage differs')
    values = {stem: values[stem] for stem in stems}
    cache = a.output / 'candidates.json.gz'
    save_candidates(cache, values)
    save_checkpoint(a.output / 'native-post.pth', posts)
    write_json(a.output / 'report.json', {'protocol': 'mmd-r15-candidates-v1', 'candidate_family': 'deim', 'architecture': 'DEIMv2-DINOv3-L',
        'images': len(values), 'image_stems': stems, 'classes': list(CLASSES), 'preview': a.preview,
        'training_images': 1400, 'h600_training_overlap': False,
        'checkpoint_sha256': digest(path), 'checkpoint_path': str(path), 'checkpoint_epoch': ck['last_epoch'] + 1,
        'checkpoint_selection_bias': a.weights == 'best', 'candidate_sha256': digest(cache),
        'native_post_sha256': digest(a.output / 'native-post.pth'), 'loaded_ema_sha256': fingerprint.hexdigest(),
        'identity': ident, 'dimensions': dimensions, 'records': records,
        'native_score_artifact': 'native-score.json',
        'inference': {'precision': 'FP32', 'loader': 'official validation RGB square1024/ImageNet normalize',
            'postprocess': 'official flattened query-class top300; threshold0; clip boxes, no NMS'},
        'native_coco_at_checkpoint': ck['r15_telemetry']['native']})


def native_score(a):
    p = plan(a)
    runtime(p)
    import torch
    from faster_coco_eval import COCO
    from engine.data import CocoEvaluator
    from r11_candidate_eval import _read_rows
    report = json.loads((a.output / 'report.json').read_bytes())
    score_args = deepcopy(a)
    score_args.name = report['identity']['run']
    if (report['identity'] != identity(score_args, p) or report['candidate_sha256'] != digest(a.output / 'candidates.json.gz') or
            report['native_post_sha256'] != digest(a.output / 'native-post.pth')):
        raise ValueError('Candidate/native evidence identity differs')
    posts = torch.load(a.output / 'native-post.pth', map_location='cpu', weights_only=False)
    bank = _read_rows(a.output / 'candidates.json.gz')
    if set(bank) != set(report['image_stems']) or len(bank) != report['images']:
        raise ValueError('Native scoring candidate coverage differs')
    converted = {}
    for record in report['records']:
        stem, image_id = record['stem'], record['image_id']
        w, h = report['dimensions'][stem]
        rows = bank[stem]
        converted[image_id] = {'boxes': torch.tensor([[b.xyxy[0]*w, b.xyxy[1]*h, b.xyxy[2]*w, b.xyxy[3]*h]
            for b in rows], dtype=torch.float32).reshape(-1, 4),
            'labels': torch.tensor([b.category for b in rows], dtype=torch.int64),
            'scores': torch.tensor([b.confidence for b in rows], dtype=torch.float32)}
    coco = COCO(str(ROOT / p['data_root'] / 'val.json'))
    result = {'protocol': 'mmd-r15-deimv2-native-score-v1', 'images': report['images'],
              'preview': report['preview'], 'checkpoint_selection_bias': report['checkpoint_selection_bias']}
    for name, predictions in (('full_post', posts), ('converted', converted)):
        evaluator = CocoEvaluator(coco, ['bbox'])
        evaluator.update(predictions)
        evaluator.synchronize_between_processes()
        evaluator.accumulate()
        evaluator.summarize()
        result[name] = {'coco_eval_bbox': evaluator.coco_eval['bbox'].stats.tolist(),
                        'max_dets': evaluator.coco_eval['bbox'].params.maxDets}
    result['conversion_ap_delta'] = result['converted']['coco_eval_bbox'][0] - result['full_post']['coco_eval_bbox'][0]
    if not report['preview']:
        expected = report['native_coco_at_checkpoint']['coco_eval_bbox'][0]
        result['checkpoint_ap_delta'] = result['full_post']['coco_eval_bbox'][0] - expected
        # The in-training live EMA and the reloaded fp32 checkpoint are different computation paths; COCO AP
        # amplifies tiny score differences through ranking/matching. Bitwise equality is not a contract; this
        # bound only catches wrong weights, preprocessing, class mapping or coordinate errors.
        result['checkpoint_ap_sanity_bound'] = CHECKPOINT_AP_SANITY_BOUND
        if abs(result['checkpoint_ap_delta']) > CHECKPOINT_AP_SANITY_BOUND:
            write_json(a.output / 'native-score.json', result)
            raise ValueError('Full export native AP differs from checkpoint evaluation')
    write_json(a.output / 'native-score.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'memory_probe', 'fit', 'inspect', 'collect', 'native_score'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--name', default='unused')
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--interrupt-after-epoch', type=int, choices=(1, 2))
    parser.add_argument('--weights', choices=('final', 'best'), default='final')
    parser.add_argument('--preview', '--preview24', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.mode in ('memory_probe', 'collect', 'native_score') and args.output is None:
        parser.error('memory_probe/collect/native_score require --output')
    if args.mode in ('fit', 'inspect', 'collect') and args.name == 'unused':
        parser.error('fit/inspect/collect require --name')
    result = globals()[args.mode](args)
    if result is not None:
        print(json.dumps(result, allow_nan=False))
