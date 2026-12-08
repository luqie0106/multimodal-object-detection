"""One 7-epoch R28 Best93 fork on Train1400; nothing is written into the parent run."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import r28_deimv2 as R
import r28_managed_worker as M
from r11_deim import ROOT, write_json
from r11_deim_runtime import assert_fp32, capture_rng, cpu_state, restore_rng, tracked_schedule
from r12_deim_transforms import configure_workers
from r4b_collect_candidates import digest

B = R.base
OUT = ROOT / 'runs/ops/r33-best93'
RUN = OUT / 'train'
PLAN = ROOT / 'mmd_r33_best93.json'
PARENT_CONFIG = ROOT / 'mmd_r28_deimv2_x.json'
START = 93


def read(path):
    return json.loads(path.read_bytes())


def parent_args(plan):
    return SimpleNamespace(name=plan['parent'], config=PARENT_CONFIG)


def parent_identity(plan, p):
    return {**R.identity(parent_args(plan), p), 'r28_recovery_contract': M.contract()}


def child_identity(plan, parent):
    return {'protocol': 'mmd-r33-best93-v1', 'run': 'r33-best93', 'parent_identity': parent,
            'parent_checkpoint_sha256': plan['parent_best_sha256'], 'recipe': plan,
            'recipe_sha256': digest(PLAN), 'trainer_sha256': digest(Path(__file__))}


def parent_checkpoint(plan, endpoint, parent, p):
    sha = plan['parent_' + endpoint + '_sha256']
    if endpoint == 'best':
        path = ROOT / 'runs/ops/r32-archive' / plan['parent'] / f'best-epoch093-{sha}.pth'
    else:
        path = ROOT / 'runs/rgbdt' / plan['parent'] / 'last.pth'
    if digest(path) != sha:
        raise ValueError(f'{endpoint} SHA differs')
    state = B.load_checkpoint(path, parent, p)
    if state['last_epoch'] + 1 != (START if endpoint == 'best' else 100):
        raise ValueError('Unexpected parent epoch')
    return state


def configuration(plan, p):
    # Build pristine R28 config in our own directory. Write the actual training config separately.
    cfg = R.configuration(p, RUN, write=True)
    loader = cfg.yaml_cfg['train_dataloader']
    policy, collate = loader['dataset']['transforms']['policy'], loader['collate_fn']
    if (policy['epoch'] != [4, 50, 92] or collate['copyblend_epochs'] != [4, 92] or
            collate['copyblend_prob'] != 0.5 or collate['mixup_epochs'] != [4, 50] or
            collate['base_size_repeat'] is not None):
        raise ValueError('R28 medium augmentation policy changed')
    policy['epoch'][-1] = collate['copyblend_epochs'][-1] = plan['aug_end_exclusive']
    # No multiscale, no EMA restart. Only the two cutoffs above are overridden.
    cfg.tuning = cfg.resume = None
    effective = deepcopy(read(RUN / 'effective_config.yml'))
    effective['train_dataloader'] = deepcopy(loader)
    write_json(RUN / 'r33-effective.json', {'config': effective, 'tail': plan})
    return cfg


def schedule_class(base, plan):
    class Tail(tracked_schedule(base)):
        def step(self, current_iter, optimizer):
            count = self.spec['iter_per_epoch']
            progress = (current_iter + 1 - START * count) / ((plan['endpoint_epoch'] - START) * count)
            if not 0 <= progress <= 1 or current_iter != self.last_iter + 1:
                raise ValueError('Tail scheduler must advance the restored clock exactly once per minibatch')
            end = plan['lr_final_fraction_of_parent_floor']
            fraction = end + (1 - end) * (1 + math.cos(math.pi * progress)) / 2
            for group, floor in zip(optimizer.param_groups, self.min_lrs, strict=True):
                group['lr'] = floor * fraction
            self.last_iter = current_iter
            return optimizer
    return Tail


def live(plan, parent, p):
    import torch
    from engine.solver import det_engine
    cfg = configuration(plan, p)
    configure_workers(cfg)
    model, criterion, post = cfg.model.cuda(), cfg.criterion.cuda(), cfg.postprocessor.cuda()
    rows = {}
    for name in ('best', 'final'):
        ck = parent_checkpoint(plan, name, parent, p)
        model.load_state_dict(ck['model'], strict=True)
        reference = ck['r15_telemetry']['native']['coco_eval_bbox'][0]
        del ck
        native, _ = det_engine.evaluate(model, criterion, post, cfg.val_dataloader, cfg.evaluator, torch.device('cuda'))
        ap = native['coco_eval_bbox'][0]
        rows[name] = {'checkpoint_sha256': plan['parent_' + name + '_sha256'], 'live_native': native,
                      'training_ema_native_ap': reference, 'live_minus_ema_pp': 100*(ap-reference)}
    write_json(OUT / 'live.json', {'split': 'H600', 'images': 600, 'results': rows})


def fit(plan, parent, ident, p):
    import torch
    from engine.misc import dist_utils
    from engine.solver._solver import BaseSolver
    from engine.solver import det_engine
    from engine.optim.lr_scheduler import FlatCosineLRScheduler

    path = RUN / 'last.pth'
    previous = B.load_checkpoint(path, ident, p) if path.exists() else parent_checkpoint(plan, 'best', parent, p)
    precision = M.precision(previous)
    epoch0 = previous['last_epoch'] + 1
    if not (START <= epoch0 <= plan['endpoint_epoch']):
        raise ValueError('Unexpected restore epoch')
    dist_utils.setup_seed(p['seed'])
    cfg = configuration(plan, p)
    solver = BaseSolver(cfg)
    solver.train()
    configure_workers(cfg)
    count = len(solver.train_dataloader)
    if count != 700 or len(solver.val_dataloader.dataset) != 600:
        raise ValueError('R28 split/batch changed')
    solver.lr_scheduler = schedule_class(FlatCosineLRScheduler, plan)(solver.optimizer, lr_gamma=cfg.lr_gamma,
        iter_per_epoch=count, total_epochs=p['epochs'], warmup_iter=cfg.warmup_iter,
        flat_epochs=p['flat_epoch'], no_aug_epochs=p['no_aug_epoch'])
    solver.load_state_dict(previous)
    steps = max(float(v['step']) for v in solver.optimizer.state.values())
    groups = [g['lr'] for g in solver.optimizer.param_groups]
    if (steps != max(float(v['step']) for v in previous['optimizer']['state'].values()) or
            len(solver.optimizer.state) != 685 or solver.lr_scheduler.state_dict() != previous['lr_scheduler'] or
            groups != [g['lr'] for g in previous['optimizer']['param_groups']] or
            solver.scaler.state_dict() != previous['scaler'] or solver.ema.updates != previous['ema']['updates'] or
            solver.last_epoch + 1 != epoch0):
        raise ValueError('Incomplete solver restore')
    B.verify_qkv_masks(solver.model.state_dict(), previous['model'])
    B.verify_qkv_masks(solver.ema.module.state_dict(), previous['ema']['module'])
    restore_rng(previous['rng'])
    history_best = previous['r15_best']  # Historical metadata; not a selection rule for this run.
    write_json(RUN / f'restore-{epoch0:03}.json', {'identity': ident, 'epoch': epoch0,
        'optimizer_steps': steps, 'optimizer_groups_lr': groups, 'precision': precision,
        'ema_updates': solver.ema.updates, 'scaler': solver.scaler.state_dict(),
        'scheduler': solver.lr_scheduler.state_dict(), 'restored_rng': sorted(previous['rng'])})
    del previous
    train_epoch, _ = B.epoch_function(det_engine)
    for epoch in range(epoch0, plan['endpoint_epoch']):
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        solver.train_dataloader.set_epoch(epoch)
        metrics = train_epoch(True, solver.lr_scheduler, solver.model, solver.criterion,
            solver.train_dataloader, solver.optimizer, solver.device, epoch,
            max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=solver.ema, scaler=solver.scaler,
            lr_warmup_scheduler=solver.lr_warmup_scheduler, accumulate=p['accumulate'])
        native, _ = det_engine.evaluate(solver.ema.module, solver.criterion, solver.postprocessor,
            solver.val_dataloader, solver.evaluator, solver.device)
        applied = max(float(v['step']) for v in solver.optimizer.state.values())
        if (not all(math.isfinite(float(v)) for v in metrics.values()) or applied <= steps or
                not 0 < native['coco_eval_bbox'][0] <= 1 or solver.ema.updates != (epoch+1)*88 or
                solver.lr_scheduler.last_iter != (epoch+1)*count-1):
            raise ValueError('Unhealthy epoch')
        info = {'train': metrics, 'native': native, 'epoch': epoch+1, 'epoch_seconds': perf_counter()-start,
                'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
                'optimizer_steps': applied, 'ema_updates': solver.ema.updates,
                'group_lrs': [g['lr'] for g in solver.optimizer.param_groups]}
        solver.last_epoch = epoch
        state = cpu_state(solver.state_dict())
        for key in ('model', 'ema', 'optimizer'):
            assert_fp32(state[key], key)
        state.update(r15_identity=ident, rng=capture_rng(), r15_best=history_best, r15_telemetry=info)
        write_json(RUN / f'epoch-{epoch+1:03}.json', info)
        B.save_checkpoint(path, state)
        del state
        steps = applied
    write_json(RUN / 'complete.json', {'epoch': plan['endpoint_epoch'], 'identity': ident,
               'checkpoint_path': str(path), 'checkpoint_sha256': digest(path)})


def collect(plan, ident, p):
    # Reuse the exact R28 query/coordinate serialization. Only adapt the run root and fixed terminal epoch.
    from r7_rtdetr import candidate_box
    import torch
    path = RUN / 'last.pth'
    complete = read(RUN / 'complete.json')
    if complete['identity'] != ident or digest(path) != complete['checkpoint_sha256']:
        raise ValueError('Incomplete fixed endpoint')
    ck = B.load_checkpoint(path, ident, p)
    epoch = ck['last_epoch'] + 1
    if epoch != plan['endpoint_epoch']:
        raise ValueError('Wrong export epoch')
    cfg = configuration(plan, p)
    model = cfg.model
    model.load_state_dict(ck['ema']['module'], strict=True)
    fingerprint = B.sha256()
    for k, v in model.state_dict().items():
        if not torch.equal(v, ck['ema']['module'][k]):
            raise ValueError(f'EMA reload differs: {k}')
        fingerprint.update(k.encode()); fingerprint.update(v.contiguous().numpy().tobytes())
    trained = ck['r15_telemetry']['native']; del ck
    model.cuda().eval()
    configure_workers(cfg)
    stems = B.prepared(ROOT / p['data_root'])['stems']['val']
    images = cfg.val_dataloader.dataset.coco.imgs
    values, posts, dims, records = {}, {}, {}, []
    with torch.inference_mode():
        for samples, targets in cfg.val_dataloader:
            i = int(targets[0]['image_id'].item()); image = images[i]
            stem = Path(image['file_name']).stem
            w, h = image['width'], image['height']
            size = torch.stack([t['orig_size'] for t in targets]).cuda()
            raw = model(samples.cuda())
            if (size.tolist() != [[w,h]] or raw['pred_logits'].shape != (1,300,12) or
                    raw['pred_boxes'].shape != (1,300,4) or stem in values):
                raise ValueError('Native export contract differs')
            post = cpu_state(cfg.postprocessor(raw, size)[0]); posts[i] = post
            if not all(torch.isfinite(v).all() for v in post.values()):
                raise ValueError('Nonfinite predictions')
            values[stem] = [row for (x,y,X,Y), label, s in zip(post['boxes'].tolist(), post['labels'].tolist(),
                post['scores'].tolist()) if (row := candidate_box(label, (x/w,y/h,X/w,Y/h), s)) is not None]
            dims[stem] = [w,h]; records.append({'stem': stem, 'image_id': i})
    if set(values) != set(stems) or len(stems) != 600:
        raise ValueError('Export requires exact H600')
    dest = OUT / 'endpoint'
    if dest.exists():
        report = read(dest / 'report.json')
        if report['identity'] != ident or report['candidate_sha256'] != digest(dest / 'candidates.json.gz') or report['checkpoint_sha256'] != complete['checkpoint_sha256']:
            raise ValueError('Conflicting existing endpoint')
        return
    tmp = OUT / ('endpoint.partial-' + uuid4().hex[:8]); tmp.mkdir()
    cache = tmp / 'candidates.json.gz'
    B.save_candidates(cache, {s:values[s] for s in stems})
    B.save_checkpoint(tmp / 'native-post.pth', posts)
    evaluator = cfg.evaluator
    evaluator.update(posts); evaluator.synchronize_between_processes(); evaluator.accumulate(); evaluator.summarize()
    native = evaluator.coco_eval['bbox'].stats.tolist()
    if abs(native[0] - trained['coco_eval_bbox'][0]) > B.CHECKPOINT_AP_SANITY_BOUND:
        raise ValueError('Reloaded native AP differs from training endpoint')
    write_json(tmp / 'report.json', {'protocol':'mmd-r15-candidates-v1', 'architecture':'DEIMv2-DINOv3-X',
        'candidate_family':'deim','images':600,'image_stems':stems,'classes':list(B.CLASSES),'preview':False,
        'training_images':1400,'h600_training_overlap':False, 'checkpoint_sha256':complete['checkpoint_sha256'],
        'checkpoint_path':str(path), 'checkpoint_epoch':epoch,'checkpoint_selection_bias':True,
        'selection':'fixed EMA endpoint descended from H600-selected Best93', 'candidate_sha256':digest(cache),
        'native_post_sha256':digest(tmp/'native-post.pth'), 'loaded_ema_sha256':fingerprint.hexdigest(),
        'identity':ident, 'dimensions':dims, 'records':records, 'native_coco_at_checkpoint':trained,
        'native_reloaded_full_post':native, 'inference':{'precision':'FP32','loader':'official validation RGB square1024/ImageNet normalize',
        'postprocess':'official flattened query-class top300; threshold0; clip boxes, no NMS'}})
    tmp.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('live','fit','collect'))
    args = parser.parse_args()
    plan = read(PLAN)
    if digest(PARENT_CONFIG) != plan['parent_recipe_sha256'] or not START < plan['endpoint_epoch'] <= 100:
        raise ValueError('Invalid R33 recipe')
    p = R.plan(parent_args(plan))
    RUN.mkdir(parents=True, exist_ok=True)
    B.runtime(p)
    parent = parent_identity(plan, p); ident = child_identity(plan, parent)
    if args.mode == 'live': live(plan, parent, p)
    elif args.mode == 'fit': fit(plan, parent, ident, p)
    else: collect(plan, ident, p)


if __name__ == '__main__':
    main()
