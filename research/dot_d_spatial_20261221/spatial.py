"""Training-only interventions for the verified H2-X path. No new inference state."""
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import box_convert, box_iou


def small(b):
    return b[:, 2] * b[:, 3] * 1024 * 576 < 32**2


def axes(b, arm, n=1024):
    """Forward edge coordinates and inverse sampling centres, in [0,1]."""
    if arm not in ('W-T', 'W-S'):
        raise ValueError(arm)
    centres = b[small(b), :2]
    if not len(centres):
        return None
    mid = (np.arange(n) + .5) / n
    offset = (mid[:, None, None] - centres[None, :, :2]) / .045
    density = 1 + 1.2 * np.exp(-.5 * offset**2).max(axis=1)
    if arm == 'W-S':
        density = np.roll(density, n // 2, axis=0)
    forward = np.vstack([np.zeros(2), density.cumsum(0)])
    forward /= forward[-1]
    edge = np.arange(n + 1) / n
    inverse = np.stack([np.interp(mid, f, edge) for f in forward.T])
    return edge, forward.T, inverse


def transport(b, maps, reverse=False):
    edge, f, _ = maps
    lo, hi = b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
    def move(p):
        return np.stack([np.interp(p[:, i], a, c) for i, curve in enumerate(f)
                         for a, c in [(curve, edge) if reverse else (edge, curve)]], 1)
    l, h = move(lo), move(hi)
    return np.c_[(h + l) / 2, h - l]


def warp_batch(x, targets, device, arm, step):
    # One transformed exposure per eligible image per two epochs; no global RNG.
    for i, t in enumerate(targets):
        if (int(t['image_id'].item()) + step // 700) % 2:
            continue
        b = t['boxes'].double().numpy()
        maps = axes(b, arm, x.shape[-1])
        if maps is None:
            continue
        xx, yy = torch.from_numpy(maps[2]).to(device, dtype=torch.float32) * 2 - 1
        grid = torch.stack(torch.meshgrid(xx, yy, indexing='xy'), -1)
        if x.device != grid.device:
            x = x.to(device)
        x[i] = F.grid_sample(x[i:i+1], grid[None], mode='bilinear',
                             padding_mode='border', align_corners=False)[0]
        t['boxes'] = torch.from_numpy(transport(b, maps)).float()
    return x.to(device), [{k: v.to(device) for k, v in t.items()} for t in targets]


def replay(args, kw, targets, arm, stats=None):
    """Use real encoder hypotheses in existing positive denoising slots only."""
    if arm not in ('Q-T', 'Q-S'):
        raise ValueError(arm)
    meta = kw['dn_meta']
    nd, nq = meta['dn_num_split']
    content, logits = args[1:3]
    assert nq == 300 and nd + nq == logits.shape[1]
    a, z = content.clone(), logits.clone()
    for i, target in enumerate(targets):
        gt = target['boxes'].float()
        ids = meta['dn_positive_idx'][i].view(meta['dn_num_group'], len(gt))
        # Top distinct owned proposals per GT. Never copy a hypothesis onto a neighbour.
        pred = logits[i, nd:].detach().float().sigmoid()
        def corners(b):
            return box_convert(b, 'cxcywh', 'xyxy')
        iou = box_iou(corners(gt), corners(pred))
        owner = iou.argmax(0)
        valid = (torch.arange(len(gt), device=gt.device)[:, None] == owner) & (iou >= .5) & (iou < .95)
        k = min(3, (len(ids) + 1) // 2)
        val, q = iou.masked_fill(~valid, -1).topk(k, dim=1)
        box = pred[q]
        opposite = torch.cat([2 * gt[:, None, :2] - box[..., :2], box[..., 2:]], -1)
        # S preserves IoU to the owner. Exclude either view crossing a border
        # or changing owner, under precisely the same rule in both arms.
        other_iou = box_iou(corners(gt), corners(opposite.flatten(0, 1)))
        ok = (val >= .5) & (other_iou.argmax(0).view_as(q) == torch.arange(len(gt), device=gt.device)[:, None])
        for boxes in (box, opposite):
            edges = corners(boxes)
            ok &= ((edges >= 0) & (edges <= 1)).all(-1)
        dst, src = ids[:k].T[ok], nd + q[ok]
        a[i, dst] = content[i, src].detach()
        z[i, dst] = logits[i, src].detach() if arm == 'Q-T' else torch.logit(opposite[ok]).to(z.dtype)
        if stats is not None:
            actual = box_iou(corners(gt), corners(z[i, dst].float().sigmoid()))
            assigned = torch.where(ok)[0]
            new = actual[assigned, torch.arange(len(dst), device=gt.device)]
            stock = logits[i, ids.flatten()].float().sigmoid()
            original = box_iou(corners(gt), corners(stock)).T.reshape(len(ids), len(gt), len(gt)).diagonal(dim1=1, dim2=2)
            stats.append(dict(gt=len(gt), positives=ids.numel(), touched=len(dst),
                              distinct=int(ok.any(1).sum()), small=int(small(gt).sum()),
                              small_touched=int((ok.any(1) & small(gt)).sum()),
                              orig75=int((original >= .75).sum()), new75=int((new >= .75).sum()),
                              removed75=int((original[:k].T[ok] >= .75).sum()),
                              max_iou_diff=float((new - val[ok]).abs().max()) if len(dst) else 0.))
    return (args[0], a, z, *args[3:]), kw


@contextmanager
def intervention(fit, model, arm, step, stats=None):
    """For a single process and the original fit.exact_step, batch=2, micro=2."""
    old = fit.batch
    handle = None
    if arm in ('W-T', 'W-S'):
        def batch(lib, rows, dev, flips):
            return warp_batch(*old(lib, rows, 'cpu', flips), dev, arm, step)
        fit.batch = batch
    elif arm in ('Q-T', 'Q-S'):
        assert not model.decoder.learn_query_content
        targets = []
        def batch(lib, rows, dev, flips):
            x, t = old(lib, rows, dev, flips)
            targets[:] = t
            return x, t
        fit.batch = batch
        def hook(module, args, kw):
            return replay(args, kw, targets, arm, stats)
        handle = model.decoder.decoder.register_forward_pre_hook(hook, with_kwargs=True)
    elif arm != 'O':
        raise ValueError(arm)
    try:
        yield
    finally:
        fit.batch = old
        if handle is not None:
            handle.remove()
