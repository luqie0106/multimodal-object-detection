"""Explicit CPU lifecycle and disposable CUDA admission, using the actual C4 objects."""
import gc
from math import ceil, isfinite
from time import perf_counter

from r39_c4 import (build, configuration, digest, identity, native_rows, plan,
                    save_checkpoint, snapshot, write_json)
from r39_runtime import assert_fp32, cpu_state, restore


def check_loader(a):
    """Bounded official-loader only: one H600 and three training batches, no model."""
    import torch
    from engine.misc.dist_utils import setup_seed
    from r39_runtime import configure_workers
    if a.workers != 0 or a.device != 'cpu' or a.threads != 1:
        raise ValueError('Bounded loader check requires CPU, workers0, threads1')
    p = plan(a)
    ident = identity(a, p)
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = configuration(a, p, a.output)
    configure_workers(cfg)
    setup_seed(p['seed'])
    rows = []
    for epoch, loader in ((None, cfg.val_dataloader), (4, cfg.train_dataloader),
                          (50, cfg.train_dataloader), (88, cfg.train_dataloader)):
        if epoch is not None:
            loader.set_epoch(epoch)
        images, targets = next(iter(loader))
        if images.shape != (loader.batch_size, 3, 1024, 1024) or not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError('RGB[0,1]/shape/finite loader contract differs')
        for target in targets:
            if target['boxes'].shape != (len(target['labels']), 4) or not torch.isfinite(target['boxes']).all():
                raise ValueError('Box shape/finite contract differs')
            if target['labels'].numel() and (target['labels'].min() < 0 or target['labels'].max() >= 12):
                raise ValueError('Class mapping differs')
            if epoch is not None and target['boxes'].numel() and (target['boxes'].min() < 0 or target['boxes'].max() > 1):
                raise ValueError('Training boxes must be normalized cxcywh')
        rows.append({'epoch_index': epoch, 'shape': list(images.shape), 'dtype': str(images.dtype),
                     'targets': [len(t['labels']) for t in targets],
                     'orig_size_wh': [t['orig_size'].tolist() for t in targets],
                     'mosaic_samples': sum(t['image_id'].numel() > 1 for t in targets),
                     'mixup_samples': sum('mixup' in t for t in targets)})
    assert cfg._model is None and not torch.cuda.is_initialized()
    report = {'passed': True, 'scope': '4 actual official loader batches; no model construction or forward',
              'identity': ident, 'runtime': a.runtime_record, 'batches': rows, 'cuda_initialized': False,
              'limitations': 'One stochastic batch per regime; not augmentation coverage or VRAM admission'}
    write_json(a.output / 'loader-check.json', report)
    return report


def prepare(a):
    """Real1024 loader/inference, then CPU128 FP32 two-step save/fresh-restore check."""
    import torch
    from engine.misc.dist_utils import setup_seed
    p = plan(a)
    ident = identity(a, p)
    a.output.mkdir(parents=True, exist_ok=False)
    setup_seed(p['seed'])
    cfg = configuration(a, p, a.output)
    objects, migrated = build(a, p, cfg)
    model = objects['model']
    images, targets = next(iter(cfg.val_dataloader))
    if images.shape != (1, 3, 1024, 1024) or images.min() < 0 or images.max() > 1:
        raise ValueError('C4 RGB validation tensor contract differs')
    model.eval()
    start = perf_counter()
    with torch.inference_mode():
        raw = model(images)
        size = torch.stack([t['orig_size'] for t in targets])
        post = cfg.postprocessor(raw, size)[0]
    if raw['pred_logits'].shape != (1, 300, 12) or not all(torch.isfinite(x).all() for x in post.values()):
        raise ValueError('CPU native prediction invalid')
    rows = native_rows({k: v.tolist() for k, v in post.items()}, *size[0].tolist())
    inference = {'shape': list(images.shape), 'seconds': perf_counter()-start,
                 'rows': len(rows), 'orig_size_wh': size.tolist()}
    del images, targets, raw, post
    cfg.train_dataloader.set_epoch(4)
    images, targets = next(iter(cfg.train_dataloader))
    loader_shape = list(images.shape)
    images = torch.nn.functional.interpolate(images, size=(128, 128), mode='bilinear', align_corners=False)

    def update(objects, cfg, step):
        objects['model'].train()
        objects['optimizer'].zero_grad(set_to_none=True)
        objects['lr_scheduler'].step(step, objects['optimizer'])
        output = objects['model'](images, targets=targets)
        loss = sum(cfg.criterion(output, targets, epoch=0, step=step, global_step=step, epoch_step=1400).values())
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite CPU lifecycle loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(objects['model'].parameters(), cfg.clip_max_norm)
        objects['optimizer'].step()
        objects['ema'].update(objects['model'])
        return float(loss.detach())

    first = update(objects, cfg, 0)
    checkpoint = a.output / 'cpu-lifecycle.pth'
    save_checkpoint(checkpoint, snapshot(objects, ident, 0, {'scope': 'CPU128 lifecycle only'}))
    del objects, model, cfg
    gc.collect()
    cfg = configuration(a, p)
    objects, _ = build(a, p, cfg, tuning=False)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    restore(objects, state)
    for name in ('model', 'ema'):
        current = objects[name].state_dict()
        current = current['module'] if name == 'ema' else current
        expected = state[name]['module'] if name == 'ema' else state[name]
        if any(not torch.equal(v, expected[k]) for k, v in current.items()):
            raise ValueError('Fresh restored tensor differs: ' + name)
    del state
    second = update(objects, cfg, 1)
    steps = max(float(x['step']) for x in objects['optimizer'].state.values())
    if steps != 2 or objects['ema'].updates != 2:
        raise ValueError('Restored optimizer/EMA did not advance')
    for name in ('model', 'ema', 'optimizer'):
        assert_fp32(objects[name].state_dict(), name)
    record = {'passed': True, 'identity': ident, 'runtime': a.runtime_record, 'transfer': migrated,
        'inference': inference, 'train_loader_shape': loader_shape,
        'cpu_lifecycle': {'shape': list(images.shape), 'losses': [first, second], 'optimizer_steps': steps,
                          'ema_updates': 2, 'fresh_objects_restored': True, 'checkpoint_sha256': digest(checkpoint)},
        'cuda_initialized': torch.cuda.is_initialized(), 'gpu_acceptance': 'pending',
        'cpu_amp': 'disabled; CUDA FP16 scaler requires real GPU admission'}
    if record['cuda_initialized']:
        raise ValueError('CPU preparation initialized CUDA')
    write_json(a.output / 'preflight.json', record)
    return record


class ProbeLoader:
    def __init__(self, loader, rows):
        self.loader, self.rows = loader, rows

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        import torch
        for images, targets in self.loader:
            if images.shape != (self.loader.batch_size, 3, 1024, 1024) or not torch.isfinite(images).all():
                raise ValueError('Real augmented RGB1024 batch contract differs')
            row = {'shape': list(images.shape), 'targets': [len(t['labels']) for t in targets],
                   'mosaic_samples': sum(t['image_id'].numel() > 1 for t in targets),
                   'mixup_samples': sum('mixup' in t for t in targets),
                   'primary_image_ids': [int(t['image_id'].reshape(-1)[0]) for t in targets]}
            if row['mixup_samples'] and (len(targets) < 2 or len(set(row['primary_image_ids'])) != len(targets)):
                raise ValueError('MixUp requires distinct physical source images')
            self.rows.append(row)
            yield images, targets
            torch.cuda.synchronize()
            row['free_mib'] = torch.cuda.mem_get_info()[0] / 2**20


class ProbeSchedule:
    def __init__(self, schedule, epoch, full, short):
        self.schedule, self.offset = schedule, epoch * (full-short)

    def step(self, index, optimizer):
        return self.schedule.step(index + self.offset, optimizer)


def memory_probe(a):
    """Highest-density source images at4/50/88, genuine augmentation/AMP/accumulation."""
    import torch
    from engine.misc.dist_utils import setup_seed
    from engine.solver import det_engine
    from r39_runtime import epoch_function
    p = plan(a)
    if not a.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('memory_probe requires explicit CUDA')
    if a.probe_images % p['batch_size'] or not 64 <= a.probe_images <= 1400:
        raise ValueError('Probe64..1400 images, divisible by batch')
    torch.cuda.set_device(torch.device(a.device))
    a.output.mkdir(parents=True, exist_ok=False)
    ident = identity(a, p)
    report = {'identity': ident, 'runtime': a.runtime_record, 'passed': False, 'phases': [],
              'limitations': 'Bounded stochastic coverage, not worst-case VRAM guarantee; full2epoch resume still required'}
    epoch_fn, text = epoch_function(det_engine)
    (a.output / 'epoch_lifecycle_source.py').write_text(text)
    try:
        for epoch in (4, p['flat_epoch'], p['epochs']-p['no_aug_epoch']):
            setup_seed(p['seed'] + epoch)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            folder = a.output / f'phase{epoch:03}'
            folder.mkdir()
            cfg = configuration(a, p, folder)
            objects, _ = build(a, p, cfg)
            base = cfg.train_dataloader
            counts = {iid: sum(not x.get('iscrowd', 0) for x in base.dataset.coco.imgToAnns.get(iid, [])) for iid in base.dataset.ids}
            indices = sorted(range(len(base.dataset)), key=lambda i: (-counts[base.dataset.ids[i]], base.dataset.ids[i]))[:a.probe_images]
            loader = type(base)(base.dataset, batch_size=base.batch_size, sampler=indices,
                num_workers=base.num_workers, collate_fn=base.collate_fn, drop_last=True,
                pin_memory=base.pin_memory, worker_init_fn=base.worker_init_fn, persistent_workers=False)
            loader.set_epoch(epoch)
            phase = {'epoch_index': epoch, 'batches': [], 'dense_source_images':
                     [{'id': base.dataset.ids[i], 'targets': counts[base.dataset.ids[i]]} for i in indices]}
            report['phases'].append(phase)
            schedule = objects['lr_scheduler']
            schedule.step(epoch * len(base), objects['optimizer'])
            start = perf_counter()
            metrics = epoch_fn(True, ProbeSchedule(schedule, epoch, len(base), len(loader)), objects['model'],
                cfg.criterion, ProbeLoader(loader, phase['batches']), objects['optimizer'], torch.device(a.device), epoch,
                max_norm=cfg.clip_max_norm, print_freq=16, ema=objects['ema'], scaler=objects['scaler'], accumulate=p['accumulate'])
            torch.cuda.synchronize()
            seconds = perf_counter()-start
            steps = max(float(x['step']) for x in objects['optimizer'].state.values())
            if steps < 2 or objects['ema'].updates != steps or not all(isfinite(float(v)) for v in metrics.values()):
                raise ValueError('Need >=2 actual AdamW updates, expected EMA boundaries, finite losses')
            for name in ('model', 'ema', 'optimizer'):
                assert_fp32(objects[name].state_dict(), name)
            samples, targets = next(iter(cfg.val_dataloader))
            with torch.inference_mode():
                raw = objects['ema'].module(samples.to(a.device))
                post = cfg.postprocessor(raw, torch.stack([t['orig_size'] for t in targets]).to(a.device))[0]
            if not all(torch.isfinite(v).all() for v in post.values()):
                raise ValueError('Nonfinite EMA inference')
            phase.update(seconds=seconds, images_per_second=a.probe_images/seconds, optimizer_steps_max=steps,
                optimizer_boundaries=ceil(len(loader)/p['accumulate']), amp_skipped_boundaries=ceil(len(loader)/p['accumulate'])-steps,
                ema_updates=objects['ema'].updates, scaler=objects['scaler'].state_dict(), metrics=metrics,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                device_total_mib=torch.cuda.get_device_properties(torch.device(a.device)).total_memory/2**20,
                minimum_observed_free_mib=min(x['free_mib'] for x in phase['batches']),
                mosaic_samples=sum(x['mosaic_samples'] for x in phase['batches']),
                mixup_samples=sum(x['mixup_samples'] for x in phase['batches']), completed=True)
            write_json(a.output / 'memory-probe.json', report)
            del objects, cfg, base, loader, samples, targets, raw, post, schedule
            gc.collect()
        first, middle, last = report['phases']
        if not first['mosaic_samples'] or (p['batch_size'] >= 2 and not first['mixup_samples']) or (p['batch_size'] == 1 and first['mixup_samples']) or any(
                phase[key] for phase in (middle, last) for key in ('mosaic_samples', 'mixup_samples')):
            raise ValueError('Probe missed required actual augmentation coverage')
        report['passed'] = True
        write_json(a.output / 'memory-probe.json', report)
        return report
    except BaseException as exc:
        report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        write_json(a.output / 'memory-probe.json', report)
        raise
