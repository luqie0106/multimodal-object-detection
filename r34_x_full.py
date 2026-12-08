"""R34 C1: original COCO X -> Train2000, one natural final100 EMA. No validation path."""
import argparse
from copy import deepcopy
import json
from math import isfinite
import os
from pathlib import Path, PureWindowsPath
import re
from time import perf_counter
from types import SimpleNamespace

import r28_deimv2 as R
from r11_deim import CLASSES, ROOT, prepared, write_json
from r11_deim_runtime import assert_fp32, capture_rng, cpu_state, restore_rng, tracked_schedule
from r28_managed_worker import precision
from r4b_collect_candidates import digest

B = R.base
OUT = ROOT / 'runs/ops/r34-x-full'
DATA, CPU, RUN = OUT / 'data', OUT / 'cpu', OUT / 'train'
R11 = ROOT / 'runs/data/mmd-r11-coco'
R28_CONFIG = ROOT / 'runs/rgbdt/mmd-r28-x-1024-cpu3/effective_config.yml'
RECIPE = ROOT / 'mmd_r28_deimv2_x.json'
FROZEN = {RECIPE: '62e5895001626f01ed8453d6d8dd3962f444056635b76b853aaef106d3db015b',
          R28_CONFIG: 'da853b70c7d279c54cb8952d509d1e89c793429b1e2dbd4b35bd011de0a48abd',
          R11 / 'manifest.json': '3b397faaad481fa53d6c1b717c271f04c152ea044a0655c8d7d85d49af7913f6',
          ROOT / 'r32_cross_recipe.json': '8406bcf24903a06ab8557a1841667c06ab30592bbf03d37e767cd0532f836408'}
SOURCES = (*R.SOURCES, 'r34_x_full.py', 'r28_managed_worker.py', 'r28_recovery.py',
           'run_mmd_r34_windows.ps1', 'r34_export.py', 'r34_evaluate.py',
           'run_mmd_r34_stage_windows.ps1', 'r5a_windows_process.ps1', 'r18_windows_gpu.ps1')
SLOT = {'base': 'V16/cross-x-realcredit', 'recipe_sha256': FROZEN[ROOT / 'r32_cross_recipe.json'],
        'replace_only': 'last XFinal proposal stream (19th)', 'weight': 4,
        'input': 'R34 final100 ema.module; FP32 RGB1024, native top300, class NMS .70 once',
        'keep': 'first 18 streams in order, WBF .75 avg, R6/R7 witnesses, original RealCredit head/cutoff/cap'}
ATTEMPT = re.compile(r'attempt-\d{8}T\d{9}Z-[0-9a-f]{8}')
SMOKE_BATCHES = 64  # densest 128 real source images at b2, 8 optimizer boundaries


def read(path):
    return json.loads(path.read_bytes())


def immutable_json(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen artifact differs: {path}')
    else:
        write_json(path, value)


def plan():
    for path, sha in FROZEN.items():
        if digest(path) != sha:
            raise ValueError(f'Frozen input hash differs: {path}')
    p = R.plan(SimpleNamespace(config=RECIPE, name='mmd-r28-x-1024'))
    for obsolete in ('notes', 'smoke_budget_seconds', 'formal_budget_seconds', 'minimum_free_mib'):
        del p[obsolete]
    return {**p, 'schema': 'mmd-r34-train2000-v1', 'id': 'r34-x-full', 'data_root': str(DATA),
            'training_images': 2000, 'validation_images': 0, 'training_annotations': 14417,
            'save_epochs': [], 'selection': 'final100 EMA only', 'aug_end_exclusive': 99,
            'updates_per_epoch': 125, 'wall_seconds': 50 * 3600, 'slot': SLOT}


def merge_r11(docs, manifest):
    """R11 image IDs are global; annotation IDs are local. Never deduplicate original GT boxes."""
    cats = [{'id': i, 'name': name} for i, name in enumerate(CLASSES)]
    full = {'images': [], 'annotations': [], 'categories': cats}
    seen_ids, seen_stems = set(), set()
    for key, n, boxes in [('train', 1400, 10389), ('val', 600, 4028)]:
        doc = docs[key]
        if doc['categories'] != cats or len(doc['images']) != n or len(doc['annotations']) != boxes:
            raise ValueError(f'{key} COCO counts or classes differ')
        local, stems = set(), []
        for image in doc['images']:
            name, i = PureWindowsPath(image['file_name']), image['id']
            stem = name.stem.casefold()
            if (name.name != image['file_name'] or not stem or stem in seen_stems or
                    type(i) is not int or i < 1 or i in seen_ids or min(image['width'], image['height']) <= 0):
                raise ValueError(f'Invalid/duplicate image ID or stem in {key}: {image}')
            seen_ids.add(i); seen_stems.add(stem); local.add(i); stems.append(name.stem)
        if stems != manifest['stems'][key]:
            raise ValueError(f'{key} R11 manifest image order differs')
        ids = set()
        for ann in doc['annotations']:
            i = ann['id']
            if type(i) is not int or i < 1 or i in ids:
                raise ValueError(f'Duplicate or invalid {key} annotation ID: {i}')
            if (ann['image_id'] not in local or ann['category_id'] not in range(len(cats)) or
                    len(ann['bbox']) != 4 or not all(isfinite(v) for v in ann['bbox']) or
                    min(ann['bbox'][2:]) <= 0 or not isfinite(ann['area']) or ann['area'] <= 0):
                raise ValueError(f'Invalid {key} annotation: {i}')
            ids.add(i)
        if ids != set(range(1, boxes + 1)):
            raise ValueError(f'{key} local annotation ID range differs')
        offset = len(full['annotations'])
        full['images'].extend(doc['images'])
        full['annotations'].extend({**a, 'id': offset + a['id']} for a in doc['annotations'])
    if (len(full['images']) != 2000 or len(full['annotations']) != 14417 or
            len({a['id'] for a in full['annotations']}) != 14417):
        raise ValueError('Merged Train2000 counts or unique annotation IDs differ')
    return full


def data(p, build=False):
    src = prepared(R11)  # verifies the source annotation hashes in the pinned manifest
    ann = DATA / 'train2000.json'
    visible = Path(src['dataset']) / 'visible'
    if visible.resolve() != (ROOT / 'datasets/Train2000/visible').resolve():
        raise ValueError('Only the original Train2000 RGB root is allowed')
    if build:
        full = merge_r11({key: read(R11 / (key + '.json')) for key in ('train', 'val')}, src)
        if not all((visible / im['file_name']).is_file() for im in full['images']):
            raise ValueError('Missing Train2000 RGB source image')
        DATA.mkdir(parents=True, exist_ok=True)
        immutable_json(ann, full)
    record = {'schema': 'r34-train2000-v1', 'source_manifest_sha256': FROZEN[R11 / 'manifest.json'],
              'source_annotation_sha256': src['annotation_sha256'], 'ann_file': str(ann),
              'annotation_sha256': digest(ann), 'images': p['training_images'], 'annotations': 14417,
              'visible': str(visible), 'remap': 'train annotation ID unchanged; val annotation ID +10389'}
    if build:
        immutable_json(DATA / 'manifest.json', record)
    elif read(DATA / 'manifest.json') != record:
        raise ValueError('Merged annotation hash/manifest differs; repeat CPU preparation')
    return record


def identity(p, d):
    w = ROOT / p['initialization']['path']
    if w.stat().st_size != p['initialization']['bytes'] or digest(w) != p['initialization']['sha256']:
        raise ValueError('Original R28 COCO initialization differs')
    return {'protocol': 'mmd-r34-x-full-v1', 'recipe': p, 'data': d,
            'r28_effective_sha256': FROZEN[R28_CONFIG], 'sources': {n: digest(ROOT / n) for n in SOURCES}}


def effective(p, d, folder):
    cfg = read(R28_CONFIG)
    del cfg['val_dataloader'], cfg['evaluator']
    cfg['output_dir'] = str(folder)
    cfg['warmup_iter'] = p['warmup_epochs'] * (p['training_images'] // p['batch_size'])
    loader = cfg['train_dataloader']
    loader['dataset'].update(ann_file=d['ann_file'], img_folder=d['visible'])
    policy, collate = loader['dataset']['transforms']['policy'], loader['collate_fn']
    policy['epoch'][-1] = p['aug_end_exclusive']
    collate.update(copyblend_epochs=[4, p['aug_end_exclusive']], stop_epoch=p['aug_end_exclusive'],
                   vis_save=str(folder / 'augmentation-vis'))
    return cfg


def configuration(p, d, folder):
    from engine.core import YAMLConfig
    cfg = effective(p, d, folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'effective_config.yml'
    immutable_json(path, cfg)
    result = YAMLConfig(str(path))
    result.yaml_cfg = deepcopy(cfg)  # exact numeric types (YAML1.1 parses JSON 5e-06 as str)
    return result


def prepare(p):
    import torch
    from engine.solver import det_engine
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1' or torch.cuda.is_initialized():
        raise RuntimeError('CPU preparation must run with CUDA disabled')
    torch.set_num_threads(1)
    torch.manual_seed(p['seed'])
    d = data(p, build=True)
    ident = identity(p, d)
    cfg = configuration(p, d, CPU)
    _, source = B.epoch_function(det_engine)  # fail early if the lifecycle hooks no longer match
    model = cfg.model.cpu().eval()
    transferred = R.transfer(model, ROOT / p['initialization']['path'])
    # No spawned workers or CUDA allocation in the concurrent CPU preflight.
    cfg.yaml_cfg['train_dataloader']['num_workers'] = 0
    loader = cfg.train_dataloader
    if len(loader.dataset) != 2000 or len(loader) != 1000 or loader.batch_size != 2:
        raise ValueError('Unexpected natural training loader')
    loader.set_epoch(98)
    images, targets = next(iter(loader))
    if images.shape != (2, 3, 1024, 1024) or not torch.isfinite(images).all() or len(targets) != 2:
        raise ValueError('Real CPU training batch differs')
    with torch.inference_mode():
        raw = model(images[:1])
    if (raw['pred_logits'].shape != (1, 300, 12) or raw['pred_boxes'].shape != (1, 300, 4) or
            not all(torch.isfinite(raw[k]).all() for k in ('pred_logits', 'pred_boxes')) or torch.cuda.is_initialized()):
        raise ValueError('CPU model readiness failed')
    lifecycle = cpu_lifecycle(cfg, model, images, targets, p)
    write_json(CPU / 'ready.json', {'passed': True, 'identity': ident, 'transfer': transferred,
               'input_shape': list(images.shape), 'forward_logits_shape': list(raw['pred_logits'].shape),
               'epoch_hook_bytes': len(source.encode()), 'cpu_lifecycle': lifecycle, 'cuda_initialized': False})


def cpu_lifecycle(cfg, model, images, targets, p):
    """One tiny CPU update, fresh state restoration, and the changed 1000-batch clock."""
    import torch
    from engine.optim import ModelEMA
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    optimizer = cfg.optimizer
    _ = cfg.lr_scheduler  # seed initial_lr, matching solver_for
    criterion = cfg.criterion
    ema = ModelEMA(model, decay=p['ema_decay'], warmups=p['ema_warmups'])
    scheduler_type = tracked_schedule(FlatCosineLRScheduler)
    kwargs = dict(lr_gamma=cfg.lr_gamma, iter_per_epoch=1000, total_epochs=100,
                  warmup_iter=cfg.warmup_iter, flat_epochs=cfg.flat_epoch, no_aug_epochs=cfg.no_aug_epoch)
    schedule = scheduler_type(optimizer, **kwargs)
    small = torch.nn.functional.interpolate(images, size=(128, 128), mode='bilinear', align_corners=False)
    model.train(); optimizer.zero_grad(set_to_none=True)
    losses = criterion(model(small, targets=targets), targets, epoch=0, step=0, global_step=0, epoch_step=1000)
    loss = sum(losses.values())
    require(torch.isfinite(loss).item(), 'CPU lifecycle loss is nonfinite')
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_max_norm)
    optimizer.step(); ema.update(model); schedule.step(0, optimizer)
    state = cpu_state(dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                           schedule=schedule.state_dict(), rng=capture_rng()))
    assert_fp32(state)
    path = CPU / 'lifecycle.pth'; B.save_checkpoint(path, state)
    restored = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(restored['model'], strict=True)
    # Recreate with the original parameter groups before loading their serialized state.
    # PyTorch 2.7 inserts this internal flag in defaults, but AdamW's constructor rejects it.
    defaults = {k: v for k, v in optimizer.defaults.items() if k != 'decoupled_weight_decay'}
    fresh_optimizer = type(optimizer)(optimizer.param_groups, **defaults)
    fresh_optimizer.load_state_dict(restored['optimizer'])
    fresh_ema = ModelEMA(model, decay=p['ema_decay'], warmups=p['ema_warmups'])
    fresh_ema.load_state_dict(restored['ema'])
    fresh_schedule = scheduler_type(fresh_optimizer, **kwargs)
    fresh_schedule.load_state_dict(restored['schedule']); restore_rng(restored['rng'])
    require(fresh_schedule.state_dict() == schedule.state_dict() and fresh_ema.updates == 1 and
            optimizer_steps(fresh_optimizer) == 1 and all(torch.equal(v, restored['ema']['module'][k])
            for k, v in fresh_ema.module.state_dict().items()), 'CPU state restore differs')
    clocks = []
    for step in (2999, 50000, 91999, 99999):
        fresh_schedule.step(step, fresh_optimizer)
        lrs = [g['lr'] for g in fresh_optimizer.param_groups]
        require(all(isfinite(x) and x > 0 for x in lrs), 'Invalid full-data scheduler clock')
        clocks.append(dict(iteration=step, lrs=lrs))
    return dict(shape=list(small.shape), loss=float(loss.detach()), optimizer_steps=1, ema_updates=1,
                state_restored=True, checkpoint_sha256=digest(path), schedule_clocks=clocks)


def solver_for(cfg, p, initialize):
    from engine.misc import dist_utils
    from engine.solver._solver import BaseSolver
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from r12_deim_transforms import initialize_worker
    class Solver(BaseSolver):
        def load_tuning_state(self, path):
            self.transfer_record = R.transfer(self.model, path)

    dist_utils.setup_seed(p['seed'])
    cfg.tuning = str(ROOT / p['initialization']['path']) if initialize else None
    s = Solver(cfg)
    # BaseSolver.train() unconditionally constructs a val loader and evaluator. Keep its
    # training setup order (including initial_lr and native warmup), omitting those two.
    s._setup()
    s.optimizer, s.lr_scheduler, s.lr_warmup_scheduler = cfg.optimizer, cfg.lr_scheduler, cfg.lr_warmup_scheduler
    loader = cfg.train_dataloader
    loader.worker_init_fn = initialize_worker
    s.train_dataloader = dist_utils.warp_loader(loader, shuffle=loader.shuffle)
    if (len(loader.dataset) != 2000 or len(loader) != 1000 or loader.batch_size != 2 or
            len(loader) // p['accumulate'] != 125 or s.scaler is None or not s.scaler.is_enabled()):
        raise ValueError('Expected one CUDA device, AMP and 1000 real b2 microbatches per epoch')
    s.lr_scheduler = tracked_schedule(FlatCosineLRScheduler)(s.optimizer, lr_gamma=cfg.lr_gamma,
        iter_per_epoch=len(loader), total_epochs=100, warmup_iter=cfg.warmup_iter,
        flat_epochs=cfg.flat_epoch, no_aug_epochs=cfg.no_aug_epoch)
    return s


def optimizer_steps(opt):
    return max((float(v['step']) for v in opt.state.values()), default=0.)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def smoke(p, d, ident, log):
    import torch
    from engine.solver import det_engine
    cfg = configuration(p, d, log / 'smoke')
    s = solver_for(cfg, p, initialize=True)
    base = s.train_dataloader
    counts = base.dataset.coco.imgToAnns
    order = sorted(range(len(base.dataset)), key=lambda i: (-len(counts.get(base.dataset.ids[i], [])), base.dataset.ids[i]))
    loader = type(base)(base.dataset, batch_size=2, sampler=order[:2 * SMOKE_BATCHES],
        num_workers=base.num_workers, collate_fn=base.collate_fn, drop_last=True, pin_memory=base.pin_memory,
        worker_init_fn=base.worker_init_fn, persistent_workers=False)
    loader.set_epoch(4)
    stop = SimpleNamespace(stop_file=log / 'stop.requested')
    rows = []
    observed = B.ProbeLoader(loader, stop, rows)
    s.lr_scheduler.step(4 * len(base), s.optimizer)
    # The probe clock maps this bounded slice to the start of the real strong stage.
    sched = B.ProbeSchedule(s.lr_scheduler, 4, len(base), len(loader))
    torch.cuda.reset_peak_memory_stats()
    epoch_fn, _ = B.epoch_function(det_engine)
    metrics = epoch_fn(True, sched, s.model, s.criterion, observed, s.optimizer, s.device, 4,
        max_norm=cfg.clip_max_norm, print_freq=16, ema=s.ema, scaler=s.scaler, accumulate=8)
    torch.cuda.synchronize()
    steps = optimizer_steps(s.optimizer)
    mosaic = sum(r['mosaic_samples'] for r in rows)
    mixup = sum(r['blend_kinds'].count('mixup') for r in rows)
    peak = torch.cuda.max_memory_reserved() / 2**20
    free = min(r['free_mib_after_step'] for r in rows)
    result = {'attempt': log.name, 'identity': ident, 'ready_sha256': digest(CPU / 'ready.json'),
        'epoch_index': 4, 'batches': len(rows), 'samples': 2 * len(rows), 'optimizer_steps': steps,
        'ema_updates': s.ema.updates, 'mosaic_samples': mosaic, 'mixup_samples': mixup,
        'peak_reserved_mib': peak, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'device_total_mib': torch.cuda.get_device_properties(0).total_memory / 2**20,
        'minimum_observed_free_mib': free, 'train_metrics': metrics}
    require(len(rows) == SMOKE_BATCHES and s.ema.updates == 8 and 2 <= steps <= 8 and mosaic and mixup and
            all(isfinite(float(v)) for v in metrics.values()) and peak > 0 and free > 0,
            f'Bounded strong-stage admission failed: {result}')
    for state in (s.model.state_dict(), s.ema.module.state_dict(), s.optimizer.state_dict()):
        assert_fp32(state)
    write_json(log / 'smoke.json', {**result, 'passed': True})


def validate_smoke(record, ident, attempt, ready_sha):
    require(record.get('passed') is True and record['attempt'] == attempt and record['identity'] == ident
            and record['ready_sha256'] == ready_sha and record['batches'] == SMOKE_BATCHES
            and record['epoch_index'] == 4 and record['ema_updates'] == 8 and 2 <= record['optimizer_steps'] <= 8
            and record['mosaic_samples'] > 0 and record['mixup_samples'] > 0
            and record['minimum_observed_free_mib'] > 0 and record['peak_allocated_mib'] > 0,
            'No matching passed strong-stage GPU smoke in this attempt')


def finish(p, ident):
    # Re-read durable state: a crash after the last epoch can finish publication on resume.
    last = RUN / 'last.pth'
    ck = B.load_checkpoint(last, ident, p)
    require(ck['last_epoch'] == 99 and ck['ema']['updates'] == 12500, 'Incomplete endpoint')
    precision(ck)
    endpoint = RUN / 'final100-ema.pth'
    B.save_checkpoint(endpoint, {'ema': ck['ema'], 'last_epoch': 99, 'r34_identity': ident})
    write_json(RUN / 'complete.json', {'identity': ident, 'epochs': 100, 'boundaries': 12500,
        'applied_optimizer_steps': max(float(v['step']) for v in ck['optimizer']['state'].values()),
        'full_state_sha256': digest(last), 'selected': endpoint.name, 'ema_sha256': digest(endpoint), 'slot': SLOT})


def fit(p, d, ident, log, resume):
    import torch
    from engine.solver import det_engine
    validate_smoke(read(log / 'smoke.json'), ident, log.name, digest(CPU / 'ready.json'))
    last = RUN / 'last.pth'
    if resume:
        previous = B.load_checkpoint(last, ident, p)
        precision(previous)
    else:
        RUN.mkdir(parents=True, exist_ok=False)
        previous = None
    cfg = configuration(p, d, RUN)
    if previous and previous['last_epoch'] == 99:
        del previous
        return finish(p, ident)
    s = solver_for(cfg, p, initialize=previous is None)
    if previous:
        s.load_state_dict(previous)
        B.verify_qkv_masks(s.model.state_dict(), previous['model'])
        B.verify_qkv_masks(s.ema.module.state_dict(), previous['ema']['module'])
        if (s.last_epoch != previous['last_epoch'] or s.ema.updates != previous['ema']['updates'] or
                s.scaler.state_dict() != previous['scaler'] or s.lr_scheduler.state_dict() != previous['lr_scheduler'] or
                [g['lr'] for g in s.optimizer.param_groups] != [g['lr'] for g in previous['optimizer']['param_groups']] or
                optimizer_steps(s.optimizer) != max(float(v['step']) for v in previous['optimizer']['state'].values())):
            raise ValueError('Incomplete epoch-boundary restore')
        restore_rng(previous['rng'])
        del previous
    else:
        write_json(RUN / 'provenance.json', {'identity': ident, 'transfer': s.transfer_record})
    epoch_fn, source = B.epoch_function(det_engine)
    (RUN / 'epoch_lifecycle_source.py').write_text(source, encoding='utf-8')
    steps = optimizer_steps(s.optimizer)
    for epoch in range(s.last_epoch + 1, 100):
        if (log / 'stop.requested').exists():
            raise SystemExit(75)
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        s.train_dataloader.set_epoch(epoch)
        metrics = epoch_fn(True, s.lr_scheduler, s.model, s.criterion, s.train_dataloader, s.optimizer, s.device,
            epoch, max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=s.ema, scaler=s.scaler,
            lr_warmup_scheduler=s.lr_warmup_scheduler, writer=s.writer, accumulate=p['accumulate'])
        applied = optimizer_steps(s.optimizer)
        require(all(isfinite(float(v)) for v in metrics.values()) and 0 < applied - steps <= 125
                and s.ema.updates == (epoch+1)*125 and s.lr_scheduler.last_iter == (epoch+1)*1000-1,
                'Unhealthy epoch/optimizer/EMA/schedule clock')
        steps = applied
        s.last_epoch = epoch
        info = {'epoch': epoch+1, 'train': metrics, 'seconds': perf_counter()-start,
                'optimizer_steps': steps, 'ema_updates': s.ema.updates, 'last_iter': s.lr_scheduler.last_iter,
                'lrs': [g['lr'] for g in s.optimizer.param_groups], 'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}
        state = cpu_state(s.state_dict())
        state.update(r15_identity=ident, rng=capture_rng(), r34_telemetry=info)
        precision(state)
        B.save_checkpoint(last, state)
        del state
        write_json(RUN / f'epoch-{epoch+1:03}.json', info)
        print('R34_EPOCH', json.dumps(info), flush=True)
    del s, cfg
    finish(p, ident)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'smoke', 'fit'))
    parser.add_argument('--attempt')
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    if a.mode == 'prepare':
        if a.attempt or a.resume:
            parser.error('prepare is independent of GPU attempts')
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    elif not ATTEMPT.fullmatch(a.attempt or '') or (a.resume and a.mode != 'fit'):
        parser.error('GPU stages require a launcher attempt; only fit accepts --resume')
    p = plan()
    B.runtime(p)
    if a.mode == 'prepare':
        return prepare(p)
    log = OUT / 'attempts' / a.attempt
    req = read(log / 'request.json')
    require(req['attempt'] == a.attempt and req['gpu_authorized'] is True and
            (a.mode != 'fit' or req['resume'] == a.resume), 'GPU attempt request differs')
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'A single CUDA GPU is required')
    d = data(p)
    ident = identity(p, d)
    ready = read(CPU / 'ready.json')
    require(ready['passed'] is True and ready['identity'] == ident and ready['cuda_initialized'] is False
            and digest(CPU / 'ready.json') == req['ready_sha256'], 'CPU readiness receipt is absent or stale')
    if a.mode == 'smoke':
        return smoke(p, d, ident, log)
    return fit(p, d, ident, log, a.resume)


if __name__ == '__main__':
    main()
