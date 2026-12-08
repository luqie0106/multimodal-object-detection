"""CPU admission helpers; synthetic component tests are separate from real X readiness."""
from copy import deepcopy
import random

from r11_deim_runtime import assert_fp32, capture_rng, cpu_state, restore_rng


def equal_state(actual, expected):
    import numpy as np
    import torch
    if torch.is_tensor(actual):
        return torch.equal(actual, expected)
    if isinstance(actual, np.ndarray):
        return np.array_equal(actual, expected)
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(equal_state(v, expected[k]) for k, v in actual.items())
    if isinstance(actual, (tuple, list)):
        return len(actual) == len(expected) and all(equal_state(a, b) for a, b in zip(actual, expected))
    return actual == expected


def inspect_loader(loader):
    """Actual real loader at each boundary, including all four crop positions."""
    import torch
    records = []
    for epoch in (0, 3, 4, 49, 50, 82, 83, 91, 92, 99):
        loader.set_epoch(epoch)
        tokens = list(loader.sampler)
        if len(tokens) != 1400 or len({t[0] for t in tokens}) != 1400 or sum(t[1] >= 0 for t in tokens) != 350:
            raise ValueError('Natural epoch or crop-slot coverage differs')
        crop, native = 0, 0
        for i, (images, targets) in enumerate(loader):
            if images.shape != (2, 3, 1024, 1024) or not torch.isfinite(images).all():
                raise ValueError('Real training loader shape/values differ')
            for target in targets:
                if int(target['r38_epoch']) != epoch:
                    raise ValueError('Real loader stale epoch')
                if int(target['r38_corner']) >= 0:
                    crop += 1
                    if 'mixup' in target or target['image_id'].numel() != 1:
                        raise ValueError('Crop was remixed')
                else:
                    native += 1
            if i == 7:
                break
        if (native, crop) != (12, 4):
            raise ValueError('Real first-eight-batch slot counts differ')
        records.append(dict(epoch_index=epoch, sampled_images=16, crop_images=crop, native_images=native,
                            full_epoch_unique_images=1400, full_epoch_crop_images=350))
    return records


def native_lifecycle(cfg, p, folder):
    """Full X tiny-shape CPU update; fresh optimizer/EMA/scheduler/scaler restore."""
    import torch
    from engine.optim import ModelEMA
    import r38_train as T
    model, optimizer, criterion = cfg.model.cpu(), cfg.optimizer, cfg.criterion
    _ = cfg.lr_scheduler  # seeds initial_lr exactly as the native solver
    schedule = T.schedule_for(cfg, optimizer)
    scaler = torch.amp.GradScaler('cpu')
    ema = ModelEMA(model, decay=p['ema_decay'], warmups=p['ema_warmups'])
    cfg.train_dataloader.set_epoch(0)
    images, targets = next(iter(cfg.train_dataloader))
    images = torch.nn.functional.interpolate(images, size=(128, 128), mode='bilinear', align_corners=False)

    def update():
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss = sum(criterion(model(images, targets=targets), targets,
            epoch=0, step=0, global_step=0, epoch_step=700).values())
        T.require(torch.isfinite(loss).item(), 'Nonfinite native CPU loss')
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_max_norm)
        scaler.step(optimizer); scaler.update(); ema.update(model)
        return float(loss.detach())

    loss = update()
    schedule.step(699, optimizer)  # explicit boundary-state probe, not a trained epoch
    state = cpu_state(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), ema=ema.state_dict(),
        lr_scheduler=schedule.state_dict(), scaler=scaler.state_dict(), rng=capture_rng()))
    for key in ('model', 'optimizer', 'ema'):
        assert_fp32(state[key])
    checkpoint = folder / 'cpu-lifecycle.pth'
    T.B.save_checkpoint(checkpoint, state)
    restored = torch.load(checkpoint, map_location='cpu', weights_only=False)
    T.require(equal_state(state, restored), 'Serialized CPU state differs')
    defaults = {k: v for k, v in optimizer.defaults.items() if k != 'decoupled_weight_decay'}
    fresh_opt = type(optimizer)(optimizer.param_groups, **defaults)
    fresh_opt.load_state_dict(restored['optimizer'])
    fresh_ema = ModelEMA(model, decay=p['ema_decay'], warmups=p['ema_warmups'])
    fresh_ema.load_state_dict(restored['ema'])
    fresh_schedule = T.schedule_for(cfg, fresh_opt)
    fresh_schedule.load_state_dict(restored['lr_scheduler'])
    fresh_scaler = torch.amp.GradScaler('cpu'); fresh_scaler.load_state_dict(restored['scaler'])
    model.load_state_dict(restored['model'], strict=True); restore_rng(restored['rng'])
    T.require(equal_state(fresh_opt.state_dict(), state['optimizer']) and equal_state(fresh_ema.state_dict(), state['ema']) and
              fresh_schedule.state_dict() == state['lr_scheduler'] and fresh_scaler.state_dict() == state['scaler'] and
              equal_state(capture_rng(), state['rng']), 'CPU full-state restoration differs')
    clocks = []
    for step in (699, 2099, 35000, 58100, 64399, 69999):
        fresh_schedule.step(step, fresh_opt)
        clocks.append(dict(iteration=step, lrs=[g['lr'] for g in fresh_opt.param_groups]))
    return dict(model='full DEIMv2-X', shape=list(images.shape), loss=loss, checkpoint_sha256=T.digest(checkpoint),
        model_restored=True, fresh_optimizer_ema_scheduler_scaler=True, rng_restored=True,
        schedule_clocks=clocks, limitation='one update, not a full CPU epoch or CUDA accumulation admission')


def bounded_prepare(p, spec, loader_only=False):
    """One-thread real-data/loader admission, tiny native-epoch state; no X model allocation."""
    import os
    import numpy as np
    import torch
    from r38_data import SlotLoader, SlotSampler
    import r38_train as T
    T.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and not torch.cuda.is_initialized(), 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    ident = T.identity(p, spec)
    cfg = T.configuration(p, T.CPU, workers=0)
    full = cfg.train_dataloader
    native = full.dataset.native
    counts = native.coco.imgToAnns
    dense = sorted(range(len(native)), key=lambda i: (-len(counts.get(native.ids[i], [])), native.ids[i]))[:4]
    from research.r37_scale.crop import corner_windows
    def empty_source(corner, excluded):
        # CPU fixture selection only; formal slot selection never consults GT.
        for i in range(len(native)):
            if i in excluded: continue
            image = native.coco.imgs[native.ids[i]]
            x,y,r,b = corner_windows((image['width'], image['height']))[corner]
            boxes = counts.get(native.ids[i], [])
            if all(ann.get('iscrowd', 0) or
                   min(r, ann['bbox'][0]+ann['bbox'][2])-max(x, ann['bbox'][0]) < 1 or
                   min(b, ann['bbox'][1]+ann['bbox'][3])-max(y, ann['bbox'][1]) < 1 for ann in boxes):
                return i
        raise ValueError('No real empty-window fixture available')
    records = []
    for epoch in (4, 50, 92):
        order = list(dict.fromkeys(dense + list(range(8))))[:8]
        sampler = SlotSampler(8, p['seed'], order); sampler.set_epoch(epoch); tokens=list(sampler)
        crop_slots = [(slot, token[1]) for slot, token in enumerate(tokens) if token[1]>=0]
        for slot, corner in crop_slots:
            order[slot] = empty_source(corner, set(order))
        loader = SlotLoader(full.dataset, batch_size=2, sampler=SlotSampler(8, p['seed'], order),
            collate_fn=full.collate_fn, num_workers=0, persistent_workers=False)
        loader.set_epoch(epoch)
        rows = []
        for images, targets in loader:
            T.require(images.shape == (2, 3, 1024, 1024) and torch.isfinite(images).all(), 'Real RGB batch differs')
            for target in targets:
                corner = int(target['r38_corner'])
                T.require(int(target['r38_epoch']) == epoch and torch.isfinite(target['boxes']).all(), 'Stale/invalid target')
                if corner >= 0:
                    T.require('mixup' not in target and target['image_id'].numel() == 1, 'Real crop remixed')
                    T.require(len(target['labels']) == 0, 'Selected real empty window did not stay empty')
                rows.append(dict(corner=corner, source_ids=target['image_id'].tolist(), boxes=len(target['labels']),
                                 mixup='mixup' in target))
        T.require(len(rows) == 8 and sum(r['corner'] >= 0 for r in rows) == 2, '25% real crop slots differ')
        records.append(dict(epoch_index=epoch, source_indices=order, samples=rows))
    if loader_only:
        T.require(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
        T.write_json(T.CPU/'ready.json', dict(passed=True, identity=ident, cuda_initialized=False,
            admission_scope='real RGB/COCO native R38 loader only; no model construction or checkpoint load',
            model='not constructed', loader=records, threads=1, workers=0,
            local_state_evidence='docs/evidence/r38/local_cpu.json',
            local_state_evidence_sha256=T.digest(T.ROOT/'docs/evidence/r38/local_cpu.json'),
            amp_correction_evidence_sha256=T.digest(T.ROOT/'docs/evidence/r38/final_fix_cpu.json'),
            inherited_model_evidence='docs/MMD_R28_implementation_report.md', gpu_smoke='not_run'))
        return
    from engine.optim import ModelEMA
    from engine.solver import det_engine
    # Tiny model deliberately avoids a second multi-GB X process beside R34.
    # Exact native epoch/accumulation/EMA/scheduler/scaler use generated tiny tensors;
    # the independent real loader observations above establish the data boundary.
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.head = torch.nn.Linear(3, 4); self.dropout = torch.nn.Dropout(.1)
        def forward(self, images, targets=None):
            noise = random.random()*.001 + float(np.random.rand())*.001
            return {'pred_boxes': self.head(self.dropout(images.mean((2, 3)))) + noise}
    class Criterion(torch.nn.Module):
        def forward(self, output, targets, **metas):
            return {'loss_bbox': output['pred_boxes'].square().mean()}
    class SmallLoader:
        def __len__(self): return 700
        def __iter__(self):
            # Exact 700-batch/88-boundary clock on generated tiny inputs only.
            for i in range(700):
                yield torch.full((2, 3, 16, 16), (i%12+1)/12), [dict(boxes=torch.empty(0,4), labels=torch.empty(0,dtype=torch.long)) for _ in range(2)]
    def fresh():
        model = Tiny()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00025, betas=(.9,.999), weight_decay=.000125)
        for group in optimizer.param_groups: group['initial_lr'] = group['lr']
        ema = ModelEMA(model, decay=p['ema_decay'], warmups=p['ema_warmups'])
        return model, optimizer, ema, T.schedule_for(cfg, optimizer), torch.amp.GradScaler('cpu')
    def snapshot(objects):
        m, o, e, s, scale = objects
        return cpu_state(dict(model=m.state_dict(), optimizer=o.state_dict(), ema=e.state_dict(),
            lr_scheduler=s.state_dict(), scaler=scale.state_dict(), rng=capture_rng()))
    epoch_fn, source = T.B.epoch_function(det_engine)
    def update(objects, epoch):
        m, o, e, schedule, scale = objects
        return epoch_fn(True, schedule, m, Criterion(), SmallLoader(), o, torch.device('cpu'), epoch,
            max_norm=cfg.clip_max_norm, print_freq=100, ema=e, scaler=scale, accumulate=8)
    original = fresh(); update(original, 3); state = snapshot(original)
    T.B.save_checkpoint(T.CPU/'bounded-lifecycle.pth', state)
    saved = torch.load(T.CPU/'bounded-lifecycle.pth', map_location='cpu', weights_only=False)
    T.require(equal_state(saved, state), 'CPU serialization changed state')
    update(original, 4); uninterrupted = snapshot(original)
    rebuilt = fresh(); m, o, e, schedule, scale = rebuilt
    m.load_state_dict(saved['model']); o.load_state_dict(saved['optimizer']); e.load_state_dict(saved['ema'])
    schedule.load_state_dict(saved['lr_scheduler']); scale.load_state_dict(saved['scaler']); restore_rng(saved['rng'])
    update(rebuilt, 4); resumed = snapshot(rebuilt)
    T.require(equal_state(resumed, uninterrupted) and resumed['ema']['updates'] == 176 and
              resumed['lr_scheduler']['last_iter'] == 3499,
              'CPU resumed epoch changed RNG/model/optimizer/EMA/scheduler/scaler')
    for key in ('model','optimizer','ema'): assert_fp32(resumed[key])
    T.require(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    T.write_json(T.CPU/'ready.json', dict(passed=True, identity=ident, cuda_initialized=False,
        admission_scope='real RGB/COCO native loader + tiny native-epoch full-state CPU; inherited R28 X model admission',
        model='tiny linear/dropout CPU; no full-X construction or inference', source_indices=order,
        loader=records, cpu_lifecycle=dict(shape=[2,3,16,16], resume_bitwise_equal=True, ema_updates=176,
            microbatches_per_probe_epoch=700, optimizer_boundaries_per_epoch=88,
            optimizer_steps=T.optimizer_steps(o), checkpoint_sha256=T.digest(T.CPU/'bounded-lifecycle.pth')),
        inherited_model_evidence='docs/MMD_R28_implementation_report.md: original X 972 tensors, 17 reset; no architecture changes',
        epoch_hook_bytes=len(source.encode()), gpu_smoke='not_run', threads=1))
