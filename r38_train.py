"""R38 C3-X: original public COCO initialization, natural Train1400 Final100 EMA.

R28 model/config/epoch/accumulation/loss and R33/R34 full-state lifecycle are
reused. The only training change is the batch-aligned R38 crop-slot loader.
"""
import argparse
from copy import deepcopy
import json
from math import isfinite
import os
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

import r28_deimv2 as R
from r11_deim import ROOT, prepared, write_json
from r11_deim_runtime import assert_fp32, capture_rng, cpu_state, restore_rng, tracked_schedule
from r28_managed_worker import precision
from r4b_collect_candidates import digest
from r38_runtime import epoch_function, new_counters, validate_counters

B = R.base
OUT = ROOT / 'runs/ops/r38-c3'
CPU, RUN = OUT / 'cpu', OUT / 'train'
RECIPE = ROOT / 'mmd_r38_c3.json'
SOURCES = (*R.SOURCES, 'r28_managed_worker.py', 'r28_recovery.py', 'research/r37_scale/crop.py',
           'r38_data.py', 'r38_train.py', 'r38_export.py', 'r38_cpu.py', 'r38_runtime.py', 'r38_gpu_admission.py',
           'run_mmd_r38_windows.ps1', 'r5a_windows_process.ps1', 'r18_windows_gpu.ps1')
ATTEMPT = re.compile(r'attempt-\d{8}T\d{9}Z-[0-9a-f]{8}')


def read(path):
    return json.loads(Path(path).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan():
    spec = read(RECIPE)
    parent = ROOT / spec['parent_recipe']
    require(digest(parent) == spec['parent_recipe_sha256'], 'Frozen R28 recipe differs')
    p = R.plan(SimpleNamespace(config=parent, name='mmd-r28-x-1024'))
    require(spec['schema'] == 'mmd-r38-c3-v1' and spec['crop_fraction'] == .25 and
            spec['crop_scale'] == .625 and spec['crop_min_side_pixels'] == 1 and
            spec['training_images'] == 1400 and spec['checkpoint_epoch'] == 100 and
            (spec['batch_size'], spec['accumulate']) == (2, 8) and
            spec['smoke_epochs'] == [4, 50, 92] and spec['smoke_batches_per_phase'] == 64 and
            p['imgsz'] == 1024 and (p['batch_size'], p['accumulate']) == (2, 8), 'Frozen R38 C3 recipe differs')
    return p, spec


def identity(p, spec):
    data = prepared(ROOT / p['data_root'])
    weight = ROOT / p['initialization']['path']
    require(weight.stat().st_size == p['initialization']['bytes'] and
            digest(weight) == p['initialization']['sha256'], 'Original public COCO X init differs')
    for key, images, annotations in [('train', 1400, 10389), ('val', 600, 4028)]:
        doc = read(ROOT / p['data_root'] / (key + '.json'))
        require(len(doc['images']) == images and len(doc['annotations']) == annotations and
                all((Path(data['dataset']) / 'visible' / im['file_name']).is_file() for im in doc['images']),
                'Missing/faulty frozen real RGB data: ' + key)
    return {'protocol': 'mmd-r38-c3-v1', 'training_images': 1400, 'checkpoint_epoch': 100,
            'recipe': p, 'c3': spec, 'recipe_sha256': digest(RECIPE),
            'data_manifest_sha256': digest(ROOT / p['data_root'] / 'manifest.json'),
            'annotation_sha256': data['annotation_sha256'],
            'sources': {name: digest(ROOT / name) for name in SOURCES}}


def configuration(p, folder, workers=None):
    from r38_data import wrap_loader
    folder.mkdir(parents=True, exist_ok=True)
    cfg = R.configuration(p, folder, write=True)
    cfg.tuning = cfg.resume = None
    loader = cfg.yaml_cfg['train_dataloader']
    require(loader['dataset']['transforms']['policy']['epoch'] == [4, 50, 92] and
            loader['collate_fn']['copyblend_epochs'] == [4, 92] and
            loader['collate_fn']['mixup_epochs'] == [4, 50] and
            loader['collate_fn']['base_size_repeat'] is None, 'Original R28 augmentation changed')
    if workers is not None:
        cfg.yaml_cfg['train_dataloader']['num_workers'] = workers
        cfg.yaml_cfg['val_dataloader']['num_workers'] = workers
    cfg._train_dataloader = wrap_loader(cfg.train_dataloader, p['seed'])
    require(len(cfg.train_dataloader) == 700 and len(cfg.train_dataloader.dataset) == 1400,
            'R38 requires a full natural 700-batch epoch')
    return cfg


def schedule_for(cfg, optimizer):
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    return tracked_schedule(FlatCosineLRScheduler)(optimizer, lr_gamma=cfg.lr_gamma,
        iter_per_epoch=700, total_epochs=100, warmup_iter=cfg.warmup_iter,
        flat_epochs=cfg.flat_epoch, no_aug_epochs=cfg.no_aug_epoch)


def solver_for(cfg, p, initialize):
    from engine.misc import dist_utils
    from engine.solver._solver import BaseSolver
    class Solver(BaseSolver):
        def load_tuning_state(self, path):
            self.transfer_record = R.transfer(self.model, path)

    dist_utils.setup_seed(p['seed'])
    cfg.tuning = str(ROOT / p['initialization']['path']) if initialize else None
    s = Solver(cfg)
    # Same BaseSolver training setup order; Final-only run does not construct a
    # training-time H600 evaluator or call upstream best-stage rollback logic.
    s._setup()
    s.optimizer, s.lr_scheduler, s.lr_warmup_scheduler = cfg.optimizer, cfg.lr_scheduler, cfg.lr_warmup_scheduler
    s.train_dataloader = cfg.train_dataloader
    require(s.scaler is not None and s.scaler.is_enabled(), 'Production requires native CUDA AMP')
    s.lr_scheduler = schedule_for(cfg, s.optimizer)
    return s


def optimizer_steps(optimizer):
    return max((float(v['step']) for v in optimizer.state.values()), default=0.)


def load_checkpoint(path, ident, p):
    """R28 state checks with successful-update EMA accounting instead of boundary EMA."""
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    require(ck['r15_identity'] == ident, 'Checkpoint source/data/recipe identity differs')
    epochs = ck['last_epoch']+1
    require(1 <= epochs <= 100 and ck['lr_scheduler']['last_iter'] == epochs*700-1,
            'Unexpected epoch/data-progress scheduler position')
    for key in ('model', 'ema', 'optimizer'): assert_fp32(ck[key], key)
    B.verify_qkv_masks(ck['model']); B.verify_qkv_masks(ck['ema']['module'])
    precision(ck)
    validate_counters(ck['r38_counters'], ck['ema']['updates'], epochs)
    require(ck['optimizer']['state'] and max(float(v['step']) for v in ck['optimizer']['state'].values()) ==
            ck['r38_counters']['optimizer_updates'], 'Adam/counter clock differs')
    return ck


def restore_solver(s, previous):
    s.load_state_dict(previous)
    B.verify_qkv_masks(s.model.state_dict(), previous['model'])
    B.verify_qkv_masks(s.ema.module.state_dict(), previous['ema']['module'])
    require(s.last_epoch == previous['last_epoch'] and s.ema.updates == previous['ema']['updates'] and
            s.scaler.state_dict() == previous['scaler'] and s.lr_scheduler.state_dict() == previous['lr_scheduler'] and
            [g['lr'] for g in s.optimizer.param_groups] == [g['lr'] for g in previous['optimizer']['param_groups']] and
            optimizer_steps(s.optimizer) == max(float(v['step']) for v in previous['optimizer']['state'].values()),
            'Incomplete epoch-boundary restore')
    restore_rng(previous['rng'])


def prepare(p, spec):
    import torch
    from engine.solver import det_engine
    from r38_cpu import native_lifecycle, inspect_loader
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and not torch.cuda.is_initialized(),
            'Prepare requires CPU only')
    torch.set_num_threads(2)
    ident = identity(p, spec)
    torch.manual_seed(p['seed'])
    cfg = configuration(p, CPU, workers=0)
    _, source = epoch_function(det_engine)
    model = cfg.model.cpu().eval()
    transferred = R.transfer(model, ROOT / p['initialization']['path'])
    frozen = [n for n, v in model.backbone.named_parameters() if not v.requires_grad and not n.endswith('bias_mask')]
    require(not frozen, 'Unexpected frozen backbone')
    observations = inspect_loader(cfg.train_dataloader)
    images, targets = next(iter(cfg.val_dataloader))
    with torch.inference_mode():
        raw = model(images)
        post = cfg.postprocessor(raw, torch.stack([t['orig_size'] for t in targets]))
    require(images.shape == (1, 3, 1024, 1024) and raw['pred_logits'].shape == (1, 300, 12) and
            raw['pred_boxes'].shape == (1, 300, 4) and all(torch.isfinite(v).all() for v in post[0].values()),
            'CPU1024 native model/loader/postprocess failed')
    lifecycle = native_lifecycle(cfg, p, CPU)
    require(not torch.cuda.is_initialized(), 'CPU preparation initialized CUDA')
    write_json(CPU / 'ready.json', dict(passed=True, identity=ident, transfer=transferred,
        cuda_initialized=False, input_shape=list(images.shape), loader=observations,
        cpu_lifecycle=lifecycle, epoch_hook_bytes=len(source.encode()), gpu_smoke='not_run'))


class ObservedLoader:
    def __init__(self, loader, rows):
        self.loader, self.rows = loader, rows

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        import torch
        for images, targets in self.loader:
            require(images.shape == (2, 3, 1024, 1024) and torch.isfinite(images).all(), 'Invalid RGB1024 batch')
            corners = [int(t['r38_corner']) for t in targets]
            crop = all(c >= 0 for c in corners)
            kinds = ['none' if 'mixup' not in t else ('copyblend' if (t['mixup'] == 1).any() else 'mixup') for t in targets]
            require(not crop or (kinds == ['none', 'none'] and all(t['image_id'].numel() == 1 for t in targets)),
                    'Reserved crop slot was remixed')
            row = dict(crop=crop, corners=corners, targets=[len(t['labels']) for t in targets],
                       mosaic=sum(t['image_id'].numel() > 1 for t in targets), kinds=kinds)
            self.rows.append(row)
            yield images, targets
            torch.cuda.synchronize()
            row['free_mib'] = torch.cuda.mem_get_info()[0] / 2**20


def smoke(p, spec, ident, log):
    import gc
    import torch
    from engine.solver import det_engine
    from r38_data import wrap_loader
    # A new model per stage avoids mixing probe updates into formal training.
    from r38_gpu_admission import edge_probe, observe
    edges = edge_probe(p, log)
    phases = []
    epoch_fn, _ = epoch_function(det_engine)
    for epoch in spec['smoke_epochs']:
        cfg = configuration(p, log / f'probe-{epoch:03}')
        s = solver_for(cfg, p, initialize=True)
        full = s.train_dataloader
        native = full.dataset.native
        order = sorted(range(len(native)), key=lambda i: (-len(native.coco.imgToAnns.get(native.ids[i], [])), native.ids[i]))[:128]
        # Rebuild only the bounded sampler, preserving actual dataset/collator and workers.
        from r38_data import SlotLoader, SlotSampler
        loader = SlotLoader(full.dataset, batch_size=2, sampler=SlotSampler(128, p['seed'], order),
            collate_fn=full.collate_fn, num_workers=full.num_workers, pin_memory=full.pin_memory,
            worker_init_fn=full.worker_init_fn, persistent_workers=False)
        loader.set_epoch(epoch)
        rows = []
        s.lr_scheduler.step(epoch * 700, s.optimizer)
        sched = B.ProbeSchedule(s.lr_scheduler, epoch, 700, len(loader))
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        counters = new_counters()
        observations = []
        with observe(s, observations):
            metrics = epoch_fn(True, sched, s.model, s.criterion, ObservedLoader(loader, rows), s.optimizer,
                s.device, epoch, max_norm=cfg.clip_max_norm, print_freq=16, ema=s.ema, scaler=s.scaler, accumulate=8,
                counters=counters)
        torch.cuda.synchronize()
        result = dict(epoch_index=epoch, batches=len(rows), crop_samples=2*sum(r['crop'] for r in rows),
            optimizer_steps=optimizer_steps(s.optimizer), ema_updates=s.ema.updates,
            mosaic_samples=sum(r['mosaic'] for r in rows),
            mixup_samples=sum(r['kinds'].count('mixup') for r in rows),
            copyblend_samples=sum(r['kinds'].count('copyblend') for r in rows),
            seconds=perf_counter()-start, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            minimum_free_mib=min(r['free_mib'] for r in rows), metrics=metrics, counters=counters,
            max_dn_queries=max(r['dn_queries'] for r in observations),
            finite_gradient_boundaries=sum(r.get('unscaled_gradients_finite', False) for r in observations))
        write_json(log / f'probe-{epoch:03}' / 'observations.json', observations)
        validate_counters(counters, s.ema.updates)
        require(len(rows) == 64 and result['crop_samples'] == 32 and counters['boundary_attempts'] == 8 and
                2 <= result['optimizer_steps'] <= 8 and all(isfinite(float(v)) for v in metrics.values()),
                'Dense/crop/accumulation smoke failed')
        for state in (s.model.state_dict(), s.ema.module.state_dict(), s.optimizer.state_dict()):
            assert_fp32(state)
        del state
        phases.append(result)
        write_json(log / 'smoke-progress.json', {'phases': phases, 'rows': rows})
        del s, cfg, full, native, loader, sched
        gc.collect(); torch.cuda.empty_cache()
    first, middle, last = phases
    require(first['mosaic_samples'] > 0 and first['mixup_samples'] > 0 and middle['copyblend_samples'] > 0 and
            not any(last[k] for k in ('mosaic_samples', 'mixup_samples', 'copyblend_samples')),
            'Smoke did not observe original augmentation stage coverage')
    write_json(OUT / 'smoke.json', dict(passed=True, identity=ident, attempt=log.name,
        ready_sha256=digest(CPU / 'ready.json'), phases=phases, edge_probe_sha256=digest(log / 'edge-probe.json'),
        resource_policy='measured only; no automatic batch/input/epoch changes; no fixed free-memory cutoff'))


def finish(p, ident):
    ck = load_checkpoint(RUN / 'last.pth', ident, p)
    require(ck['last_epoch'] == 99 and ck['r38_counters']['boundary_attempts'] == 8800, 'Incomplete Final100')
    precision(ck)
    endpoint = RUN / 'final100-ema.pth'
    B.save_checkpoint(endpoint, {'ema': ck['ema'], 'last_epoch': 99, 'r38_identity': ident,
                                'r38_counters': ck['r38_counters']})
    write_json(RUN / 'complete.json', dict(identity=ident, epochs=100, boundaries=8800,
        applied_optimizer_steps=max(float(v['step']) for v in ck['optimizer']['state'].values()),
        full_state_sha256=digest(RUN / 'last.pth'), selected=endpoint.name, ema_sha256=digest(endpoint),
        counters=ck['r38_counters']))


def fit(p, spec, ident, log, resume, stop_after=None):
    import torch
    from engine.solver import det_engine
    admission = read(OUT / 'smoke.json')
    require(admission['passed'] is True and admission['identity'] == ident and
            admission['ready_sha256'] == digest(CPU / 'ready.json'), 'Matching passed GPU smoke required')
    last = RUN / 'last.pth'
    previous = load_checkpoint(last, ident, p) if resume else None
    counters = dict(previous['r38_counters']) if previous else new_counters()
    if previous is not None:
        precision(previous)
        if previous['last_epoch'] == 99:
            del previous
            return finish(p, ident)
        if stop_after is not None and previous['last_epoch']+1 >= stop_after:
            return
    else:
        RUN.mkdir(parents=True, exist_ok=False)
    cfg = configuration(p, RUN)
    s = solver_for(cfg, p, initialize=previous is None)
    if previous is not None:
        restore_solver(s, previous)
        write_json(log / 'restore.json', dict(epoch=s.last_epoch+1, ema_updates=s.ema.updates,
            optimizer_steps=optimizer_steps(s.optimizer), lr_scheduler=s.lr_scheduler.state_dict(),
            scaler=s.scaler.state_dict(), rng_keys=sorted(previous['rng']), checkpoint_sha256=digest(last),
            counters=counters))
        del previous
    else:
        write_json(RUN / 'provenance.json', {'identity': ident, 'transfer': s.transfer_record})
    epoch_fn, source = epoch_function(det_engine)
    (RUN / 'epoch_lifecycle_source.py').write_text(source, encoding='utf-8')
    steps = optimizer_steps(s.optimizer)
    start_run = perf_counter()
    for epoch in range(s.last_epoch+1, 100):
        if (log / 'stop.requested').exists():
            raise SystemExit(75)
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        s.train_dataloader.set_epoch(epoch)
        metrics = epoch_fn(True, s.lr_scheduler, s.model, s.criterion, s.train_dataloader, s.optimizer,
            s.device, epoch, max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=s.ema,
            scaler=s.scaler, lr_warmup_scheduler=s.lr_warmup_scheduler, writer=s.writer, accumulate=8,
            counters=counters)
        applied = optimizer_steps(s.optimizer)
        require(all(isfinite(float(v)) for v in metrics.values()) and 0 < applied-steps <= 88 and
                s.lr_scheduler.last_iter == (epoch+1)*700-1 and applied == counters['optimizer_updates'],
                'Unhealthy epoch/EMA/scheduler/optimizer clock')
        validate_counters(counters, s.ema.updates, epoch+1)
        steps, s.last_epoch = applied, epoch
        info = dict(epoch=epoch+1, train=metrics, seconds=perf_counter()-start, optimizer_steps=steps,
            ema_updates=s.ema.updates, last_iter=s.lr_scheduler.last_iter,
            lrs=[g['lr'] for g in s.optimizer.param_groups], peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
            native_samples=1050, crop_samples=350, samples=1400, microbatches=700, boundaries=88,
            counters=dict(counters))
        state = cpu_state(s.state_dict())
        state.update(r15_identity=ident, rng=capture_rng(), r38_telemetry=info, r38_counters=dict(counters))
        precision(state)
        B.save_checkpoint(last, state)
        del state
        write_json(RUN / f'epoch-{epoch+1:03}.json', info)
        print('R38_EPOCH', json.dumps(info), flush=True)
        if stop_after is not None and epoch+1 == stop_after:
            write_json(log / f'epoch{stop_after}-throughput.json', dict(identity=ident,
                checkpoint_sha256=digest(last), completed_epoch=stop_after, telemetry=info,
                estimated_100_epoch_hours=info['seconds']*100/3600,
                resource_decision='measurement only; fixed 100-epoch endpoint and b2/a8 unchanged'))
            return
        # This is a safe pause, never an altered training endpoint. No LR/input/batch fallback.
        if epoch < 99 and perf_counter()-start_run >= spec['wall_seconds']-900:
            raise SystemExit(75)
    del s, cfg
    finish(p, ident)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'prepare-bounded', 'prepare-loader', 'smoke', 'fit'))
    parser.add_argument('--attempt')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, choices=(1, 2), help='valid full-epoch smoke checkpoint; never changes Final100')
    a = parser.parse_args()
    if a.mode in ('prepare', 'prepare-bounded', 'prepare-loader'):
        require(not a.attempt and not a.resume and not a.stop_after, 'prepare is independent of GPU attempts')
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        if a.mode in ('prepare-bounded', 'prepare-loader'):
            for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
                os.environ[name] = '1'
        if a.mode in ('prepare-bounded', 'prepare-loader') and os.name == 'nt':
            import ctypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            require(kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000), 'BelowNormal priority failed')
    else:
        require(ATTEMPT.fullmatch(a.attempt or '') and (not a.resume or a.mode == 'fit'), 'Invalid GPU attempt')
    require(not a.stop_after or a.mode == 'fit', '--stop-after is only an epoch-boundary fit probe')
    p, spec = plan()
    B.runtime(p)
    if a.mode in ('prepare-bounded', 'prepare-loader'):
        from r38_cpu import bounded_prepare
        return bounded_prepare(p, spec, loader_only=a.mode == 'prepare-loader')
    if a.mode == 'prepare':
        return prepare(p, spec)
    log = OUT / 'attempts' / a.attempt
    request = read(log / 'request.json')
    require(request['gpu_authorized'] is True and request['r34_entire_production_completed'] is True and
            request['attempt'] == a.attempt and (a.mode != 'fit' or a.resume or not request['resume']),
            'Explicit GPU + entire R34 production acknowledgement required')
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'One idle CUDA GPU required')
    ident = identity(p, spec)
    ready = read(CPU / 'ready.json')
    require(ready['passed'] is True and ready['identity'] == ident and ready['cuda_initialized'] is False and
            digest(CPU / 'ready.json') == request['ready_sha256'], 'Missing/stale real CPU readiness')
    if a.mode == 'smoke':
        return smoke(p, spec, ident, log)
    return fit(p, spec, ident, log, a.resume, a.stop_after)


if __name__ == '__main__':
    main()
