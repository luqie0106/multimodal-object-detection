"""Disposable real CUDA observations; never changes the formal R38 recipe."""
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def observe(solver, records):
    """Observe the actual native forward/loss/unscale path without replacing it."""
    import torch
    import r38_train as T

    def model_hook(module, args, output):
        meta = output.get('dn_meta') or {}
        split = meta.get('dn_num_split', [0, 300])
        records.append(dict(dn_queries=int(split[0]), matching_queries=int(split[-1])))

    def loss_hook(module, args, output):
        losses = {key: float(value.detach()) for key, value in output.items()}
        T.require(all(torch.isfinite(value).all().item() for value in output.values()),
                  'Nonfinite native matcher/FGL loss')
        records[-1]['losses'] = losses
        records[-1]['targets'] = [len(t['labels']) for t in args[1]]

    original = solver.scaler.unscale_

    def unscale(optimizer):
        result = original(optimizer)
        grads = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        finite = bool(grads) and bool(torch.stack([torch.isfinite(g).all() for g in grads]).all().item())
        records[-1]['unscaled_gradients_finite'] = finite
        records[-1]['gradient_tensors'] = len(grads)
        if not finite:
            records[-1]['nonfinite_gradients'] = [dict(name=name, nan=bool(torch.isnan(p.grad).any().item()),
                inf=bool(torch.isinf(p.grad).any().item())) for name, p in solver.model.named_parameters()
                if p.grad is not None and not torch.isfinite(p.grad).all().item()][:12]
        records[-1]['amp_scale_before_update'] = solver.scaler.get_scale()
        return result

    hooks = [solver.model.register_forward_hook(model_hook), solver.criterion.register_forward_hook(loss_hook)]
    solver.scaler.unscale_ = unscale
    try:
        yield
    finally:
        solver.scaler.unscale_ = original
        for hook in hooks:
            hook.remove()


def fixtures(full):
    """Select only admission fixtures by clipped GT count; training stays label-independent."""
    from research.r37_scale.crop import corner_windows
    native = full.dataset.native
    candidates = []
    for index, image_id in enumerate(native.ids):
        image = native.coco.imgs[image_id]
        for corner, (x, y, r, b) in enumerate(corner_windows((image['width'], image['height']))):
            count = sum(not ann.get('iscrowd', 0) and
                        min(r, ann['bbox'][0]+ann['bbox'][2])-max(x, ann['bbox'][0]) >= 1 and
                        min(b, ann['bbox'][1]+ann['bbox'][3])-max(y, ann['bbox'][1]) >= 1
                        for ann in native.coco.imgToAnns.get(image_id, []))
            candidates.append((count, index, corner))
    def pair(rows):
        result = []
        for count, index, corner in rows:
            if all(index != previous[1] for previous in result):
                result.append((count, index, corner))
            if len(result) == 2:
                return result
        raise ValueError('Missing real crop fixture pair')
    return {'empty': pair(row for row in candidates if row[0] == 0),
            'dense': pair(sorted(candidates, key=lambda row: (-row[0], row[1], row[2])))}


def edge_probe(p, log):
    import gc
    import torch
    from engine.solver import det_engine
    import r38_train as T
    cfg = T.configuration(p, log / 'edge-probe')
    s = T.solver_for(cfg, p, initialize=True)
    full = s.train_dataloader
    full.set_epoch(4)
    selected = fixtures(full)
    batches = {}
    for name, rows in selected.items():
        batches[name] = full.collate_fn([full.dataset[index, corner, 4] for _, index, corner in rows])
        T.require([len(t['labels']) for t in batches[name][1]] == [r[0] for r in rows], 'Crop fixture GT differs')

    class Loader:
        def __len__(self): return 128
        def __iter__(self):
            # Allow native GradScaler calibration on both fixture types, without
            # setting/changing its initial scale or any production parameter.
            for i in range(128):
                yield batches['empty' if i < 8 or i >= 56 else 'dense']

    records, counters = [], T.new_counters()
    epoch_fn, _ = T.epoch_function(det_engine)
    s.lr_scheduler.step(4*700, s.optimizer)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with observe(s, records):
        metrics = epoch_fn(True, T.B.ProbeSchedule(s.lr_scheduler, 4, 700, 128), s.model, s.criterion,
            Loader(), s.optimizer, s.device, 4, max_norm=cfg.clip_max_norm, print_freq=16,
            ema=s.ema, scaler=s.scaler, accumulate=8, counters=counters)
    torch.cuda.synchronize()
    result = dict(fixtures=selected, records=records, counters=counters, metrics=metrics,
        seconds=perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    T.write_json(log / 'edge-probe.json', result)
    T.validate_counters(counters, s.ema.updates)
    boundaries = [r for r in records if 'unscaled_gradients_finite' in r]
    T.require(len(records) == 128 and len(boundaries) == 16 and
              sum(not r['unscaled_gradients_finite'] for r in boundaries) == counters['amp_skips'],
              'Observed AMP skips/gradient boundary count differs')
    for empty in (True, False):
        T.require(any((sum(r['targets']) == 0) == empty and r['unscaled_gradients_finite'] for r in boundaries),
                  'No finite successful empty/dense CUDA accumulation boundary')
    result['passed'] = True
    T.write_json(log / 'edge-probe.json', result)
    del s, cfg, full, batches
    gc.collect(); torch.cuda.empty_cache()
    return result
