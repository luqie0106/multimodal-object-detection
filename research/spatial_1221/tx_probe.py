"""Run from the TX MMD root in Fusion, with CUDA hidden. No queue operations."""
import os
import sys
import json
import time
import resource
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from spatial import intervention, axes, transport, small

ROOT = Path.home() / 'projects/mmd'
R = ROOT / 'runs/research'
sys.path.insert(1, str(R / 'astra-h2x-e10-e25-prepared-20261219a/source'))
import continuation as C

A = C.A


def count_cells(b):
    # Number of interior points of the stride-8 centre lattice.
    lo, hi = (b[:, :2] - b[:, 2:]/2)*128, (b[:, :2] + b[:, 2:]/2)*128
    return (np.ceil(hi-.5) - np.floor(lo-.5) - 1).prod(1)


def audit(fit, data):
    sys.path.insert(1, str(R / 'astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
    import census
    scenes = census.load('S')['scene_groups']
    scene_ids = {s: i for i, s in enumerate(sorted(set(scenes.values())))}
    fold = census.load('B')
    B = {Path(r['file_name']).stem for r in fold['images']}
    banks = [census.load(k) for k in 'FRD']
    banks[0] = banks[0]['rows']
    old_boxes = {r['id']: [] for r in fold['images']}
    for ann in fold['annotations']:
        if not ann['iscrowd']:
            old_boxes[ann['image_id']].append(ann)
    by_stem = {Path(r['file_name']).stem:old_boxes[r['id']] for r in fold['images']}
    changed = Counter()
    ledger = []
    err = affected = 0
    for img, gt in data:
        stem = Path(img['file_name']).stem
        y = np.array(gt)[:, 0]
        b = np.array(gt)[:, 1:]
        best = np.full(len(gt), np.nan)
        if stem in B:
            p = np.concatenate([np.asarray(bank[stem]) for bank in banks])
            p = p[(p[:, 3:5] > 0).all(1)]
            proposals = census.xy(p[:, 1:5])
            best = census.iou(census.xy(b), proposals).max(1)
            ann = by_stem[stem]
            native = np.array([a['bbox'] for a in ann], dtype=float)
            native[:, 2:] += native[:, :2]
            native /= np.array([img['width'],img['height']]*2)
            raw = census.iou(native, proposals).max(1)
            clipped = census.iou(native.clip(0,1), proposals).max(1)
            changed.update(raw_miss=int((raw<.5).sum()), clipped_miss=int((clipped<.5).sum()),
                           became_hit=int(((raw<.5)&(clipped>=.5)).sum()),
                           became_miss=int(((raw>=.5)&(clipped<.5)).sum()),
                           clipped_boxes=int((native!=native.clip(0,1)).any(1).sum()))
            assert np.allclose(np.sort(best), np.sort(clipped),atol=1e-6)
        focus = small(b)
        affected += int(any(focus))
        cols = [y, np.full(len(b), scene_ids[scenes[stem]]), best, focus, count_cells(b)]
        for arm in ['W-S', 'W-T']:
            maps = axes(b, arm)
            u = transport(b, maps) if maps else b
            if maps:
                assert (np.diff(maps[1]) > 0).all()
                err = max(err, np.abs(transport(u, maps, True) - b).max())
            rel = u[:, 2:] / b[:, 2:]
            cols.extend([count_cells(u), rel.prod(1), abs(np.log2(rel[:, 0]/rel[:, 1]))])
        ledger.append(np.stack(cols, axis=1))
    y, scene, best, f, o, s, sa, sr, t, ta, tr = np.concatenate(ledger).T
    def info(m):
        return dict(n=int(m.sum()), scenes=len(set(scene[m])), classes=len(set(y[m])),
                    cells_median=[float(np.median(v[m])) for v in (o,s,t)],
                    cells_under4=[int((v[m]<4).sum()) for v in (o,s,t)],
                    area_ratio_median=[float(np.median(v[m])) for v in (sa,ta)],
                    area_below_half=[int((v[m]<.5).sum()) for v in (sa,ta)],
                    aspect_factor_p95=[float(2**np.percentile(v[m],95)) for v in (sr,tr)],
                    T_more_than_S=int((t[m]>s[m]).sum()), T_less_than_S=int((t[m]<s[m]).sum()))
    j = f.astype(bool)
    return dict(B_annotation_audit=dict(changed), eligible_images=affected, train_gt=len(f), max_roundtrip_error_px=1024*err,
                small=info(j), other_on_affected_images=info(~j & (ta!=1)),
                B_no_geometry_50=info(best<.5), B_no_geometry_50_small=info((best<.5)&j),
                B_middle_small=info((best>=.5)&(best<.75)&j),
                B_fine_small=info((best>=.75)&(best<.90)&j))


def forward(fit, model, rows, flips, n, arm, stats):
    with intervention(fit, model, arm, n, stats):
        x, t = fit.batch(torch, rows, 'cpu', flips)
        y = model(x, t)
        return x, t, y


@torch.no_grad()
def readout(fit, model, data):
    totals = Counter()
    worst = 0.
    for n in range(7000, 7012):
        rows, flips = A.sampler(data, n)
        state = torch.get_rng_state()
        stats = []
        x, t, y = forward(fit, model, rows, flips, n, 'Q-T', stats)
        for item in stats:
            worst = max(worst, item.pop('max_iou_diff'))
            totals.update(item)
        if n == 7000:
            for arm in ['O', 'Q-S']:
                torch.set_rng_state(state)
                control_stats = []
                _, _, ctrl = forward(fit, model, rows, flips, n, arm, control_stats)
                for key in ['pred_boxes','pred_logits']:
                    assert torch.equal(y[key], ctrl[key])
                assert not torch.equal(y['dn_outputs'][-1]['pred_boxes'],ctrl['dn_outputs'][-1]['pred_boxes'])
            worst = max([worst] + [q["max_iou_diff"] for q in control_stats])
            del ctrl
        del x, t, y
    return dict(totals=totals, max_iou_error=worst, first_batch_main_equal=True)


def step_once(fit, model, cfg, data, z, arm):
    # Pick the first step with actual W intervention for the W probes.
    n = 7000
    if arm.startswith('W'):
        while True:
            rows, flips = A.sampler(data, n)
            if any((img['id']+n//700)%2 == 0 and small(np.array(gt)[:, 1:]).any() for img,gt in rows):
                break
            n += 1
    rows, flips = A.sampler(data, n)
    opt = torch.optim.AdamW(fit.groups(model, 'X'))
    opt.load_state_dict(z['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['base_lr'] * A.lr_scale(7000)
    ema = [z['ema']['module'][k].clone() for k, _ in model.named_parameters()]
    p = model.backbone.backbone.stem.convs[0].conv.weight
    before = p.detach().clone()
    i = next(i for i, w in enumerate(model.parameters()) if w is p)
    eb = ema[i].clone()
    stats = []
    if arm=='Q-S':
        from train_step import update
        loss, gn = update(A,fit,model,cfg.criterion.train(),opt,ema,data,arm,n,stats=stats)
    else:
        with intervention(fit, model, arm, n, stats):
            loss, gn = fit.exact_step(torch, model, cfg.criterion.train(), opt, rows, 'cpu', 2, flips, validate=True)
        A.typed_ema(torch, ema, list(model.parameters()), 1-min(.999,7001/7010))
    assert not torch.equal(p, before) and not torch.equal(ema[i], eb)
    return dict(sampler_index=n, diagnosis_only=True, loss=loss, norm=gn, adam_states=len(opt.state),
                stem_max_update=float((p.detach()-before).abs().max()), ema_moved=True, replay=stats)


def main(mode):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or Path.cwd()!=ROOT:
        raise RuntimeError('TX CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    fit = C.fit_source()
    data = fit.data()
    if mode == 'warp':
        result = audit(fit, data)
    else:
        z, _ = C.load_verified(torch,C.R.INIT,C.R.INIT_SHA,7000)
        cfg = fit.cfg_variant('X','cpu')
        model = cfg.model
        model.load_state_dict(z['model'], strict=True)
        fit.set_modes(model)
        torch.set_rng_state(z['rng']['cpu'])
        if mode == 'read':
            result = readout(fit, model, data)
        else:
            result = step_once(fit, model, cfg, data, z, mode)
    result.update(mode=mode, elapsed_s=time.monotonic()-start,
                  maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  torch=torch.__version__, cuda_initialized=torch.cuda.is_initialized())
    print(json.dumps(result,allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1])
