"""B E10 frozen final-query localization only; no launcher or implicit execution."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class FrozenQueries:
    hidden: torch.Tensor
    logits: torch.Tensor
    box_logits: torch.Tensor
    box: torch.Tensor


def same_forward(model, image, meta, inverse_sigmoid):
    """Capture original head inputs, not a new detector forward or decoder edit."""
    head = model.query_head
    if (model.training or any(p.requires_grad for p in model.parameters()) or
            len(head.reg_branches) != 7 or head.num_classes != 12):
        raise ValueError('require frozen/eval B, six decoder branches plus encoder')
    refs, regression = [], []

    def capture_refs(_, args, out):
        refs.append(out[2].detach())

    def capture_delta(_, args, out):
        # Native forward later performs tmp += ref; clone before that alias changes.
        regression.append((args[0].detach(), out.detach().clone()))

    hooks = (head.transformer.register_forward_hook(capture_refs),
             head.reg_branches[5].register_forward_hook(capture_delta))
    try:
        with torch.no_grad(), torch.autocast(image.device.type, dtype=torch.bfloat16):
            outputs = head(model.extract_feat(image, meta), meta)
    finally:
        for h in hooks:
            h.remove()
    if len(refs) != 1 or len(refs[0]) != 6 or len(regression) != 2:
        raise ValueError('unexpected native reference/branch order')
    hidden, delta = regression[-1]
    if hidden.shape != (*delta.shape[:-1], 256) or delta.shape[-2:] != (300, 4):
        raise ValueError('unexpected query layout')
    with torch.autocast(image.device.type, enabled=False):
        # Exactly replay the audit's pre-additive FP32 Q32, not an inferred anchor.
        qlog = inverse_sigmoid(refs[0][-2].float()) + delta.float()
        base = qlog.sigmoid()
        if not torch.equal(base, refs[0][-1].float()):
            raise ValueError('does not replay the pinned B E10 Q32')
    return FrozenQueries(hidden.float(), outputs[0][-1].detach().float(), qlog, base)


class EndpointArms(nn.Module):
    """Zero-initialized hidden-to-box bypass and anchored original-MLP control."""
    def __init__(self, old_mlp):
        super().__init__()
        self.new = nn.Linear(256, 4)
        nn.init.zeros_(self.new.weight)
        nn.init.zeros_(self.new.bias)
        self.native_learner = deepcopy(old_mlp).float().requires_grad_(True)
        self.native_init = deepcopy(old_mlp).float().requires_grad_(False)
        if not isinstance(self.native_learner, nn.Sequential) or len(self.native_learner) != 5:
            raise ValueError('expected Linear/ReLU/Linear/ReLU/Linear')

    def forward(self, q):
        with torch.autocast(q.box.device.type, enabled=False):
            h = q.hidden.detach().float()
            d_center, d_size = self.new(h).split(2, dim=-1)
            # Bound overflow; same clean center and dimensions when both terms are zero.
            a = torch.cat(((q.box[..., :2] + q.box[..., 2:] * d_center).clamp(0, 1),
                           q.box[..., 2:] * d_size.clamp(-2, 2).exp()), dim=-1)
            d_control = self.native_learner(h) - self.native_init(h)
            c = (q.box_logits + d_control).sigmoid()
        return {'bypass': a, 'native_mlp': c}

    def optimizer(self):
        # No weight decay eroding the dead-bias control; identical LR and exposure.
        return torch.optim.AdamW([*self.new.parameters(), *self.native_learner.parameters()],
                                 lr=1e-4, weight_decay=0.)


def corner(x):
    return torch.cat((x[..., :2] - .5*x[..., 2:], x[..., :2] + .5*x[..., 2:]), dim=-1)


@torch.no_grad()
def native_targets(head, q, gt_b, gt_l, metas):
    # One original Hungarian cost evaluation, always on the frozen Q32, common
    # between arms. Matching/labels are never passed to deployment.
    _, _, t, w, n, _ = head.get_targets(list(q.logits), list(q.box), gt_b, gt_l, metas, None)
    return torch.cat(t), torch.cat(w), n


def native_loss(head, predicted, match, metas):
    """Original loss modules, normalized L1 and resized-pixel GIoU, positives only."""
    target, weight, n = match
    xy = predicted.reshape(-1, 4)
    if n < 1:
        raise ValueError('original frozen Train1400 batch unexpectedly contains no positive')
    factors = []
    for m, boxes in zip(metas, predicted):
        h, w = m['img_shape'][:2]
        factors.append(xy.new_tensor([w,h,w,h]).expand(len(boxes),4))
    f = torch.cat(factors)
    with torch.autocast(xy.device.type, enabled=False):
        l1 = head.loss_bbox(xy, target, weight, avg_factor=n)
        giou = head.loss_iou(corner(xy)*f, corner(target)*f, weight, avg_factor=n)
    return l1, giou


def fit_epoch(model, arms, opt, samples, inverse_sigmoid, on_update):
    """Shared no-gradient frozen forward, two independent heads and same rows."""
    arm_names = {'bypass': arms.new, 'native_mlp': arms.native_learner}
    i = -1
    for i, (image, metas, box, label) in enumerate(samples):
        if i % 2 == 0:
            opt.zero_grad(set_to_none=True)
        q = same_forward(model, image, metas, inverse_sigmoid)
        pred = arms(q)
        if i == 0 and not getattr(arms, '_started', False):
            if any(not torch.equal(p, q.box) for p in pred.values()):
                raise ValueError('zero-step readout does not exactly equal Q32')
            arms._started = True
        match = native_targets(model.query_head, q, box, label, metas)
        estimates = {k: native_loss(model.query_head, v, match, metas) for k,v in pred.items()}
        (sum(sum(a) for a in estimates.values()) / 2).backward()
        if i % 2:
            # Independent per-arm clipping so one arm cannot suppress the other.
            g = {k: float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
                 for k,m in arm_names.items()}
            widths = {k:pred[k][...,2:].detach().min().item() for k in pred}
            ds = {k:float((pred[k].detach()-q.box).abs().max()) for k in pred}
            if (not all(x > 0 for x in widths.values())) or g['bypass'] <= 0:
                raise ValueError('invalid boxes or no live bypass gradient')
            opt.step()
            on_update(i//2+1,g,ds,{k: [float(x.detach()) for x in v] for k,v in estimates.items()})
    if (i + 1) % 2:
        raise ValueError('unexpected partial accumulation')


@torch.no_grad()
def score_readout(head, q, arms, metas):
    """Use B's original Top100 getter; score and category tensors must not move."""
    banks = {'ref_q32': q.box, **arms(q)}
    out = {k: head.get_bboxes(q.logits[None], b[None], None, None, None, metas,
                              rescale=False, with_nms=False) for k,b in banks.items()}
    for readings in out.values():
        for (a,c),(base,cat) in zip(readings,out['ref_q32']):
            if (not torch.equal(c,cat) or not torch.equal(a[:,4],base[:,4]) or
                    not torch.isfinite(a).all() or not (a[:,2:4]>a[:,:2]).all()):
                raise ValueError('unstable native identity/order/confidence or invalid box')
    return out
