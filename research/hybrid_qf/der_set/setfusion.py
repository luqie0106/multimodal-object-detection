"""Frozen-expert query-set fusion prototype, with no dataset or weight loader."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

SOURCES, CLASSES = 3, 12


def corners(box: Tensor) -> Tensor:
    center, size = box.split(2, -1)
    return torch.cat((center - 0.5 * size, center + 0.5 * size), -1)


def pair_iou(a: Tensor, b: Tensor):
    a, b = corners(a), corners(b)
    lo, hi = torch.maximum(a[..., :, None, :2], b[..., None, :, :2]), torch.minimum(a[..., :, None, 2:], b[..., None, :, 2:])
    inter = (hi - lo).clamp_min(0).prod(-1)
    aa, ab = (a[..., 2:] - a[..., :2]).prod(-1), (b[..., 2:] - b[..., :2]).prod(-1)
    union = aa[..., :, None] + ab[..., None, :] - inter
    cover = (torch.maximum(a[..., :, None, 2:], b[..., None, :, 2:]) -
             torch.minimum(a[..., :, None, :2], b[..., None, :, :2])).clamp_min(0).prod(-1)
    iou = inter / union.clamp_min(1e-8)
    return iou, iou - (cover - union).clamp_min(0) / cover.clamp_min(1e-8)


def refined(anchor: Tensor, delta: Tensor) -> Tensor:
    # Predict continuous offsets, not a mixture of the candidate coordinates.
    p, wh = anchor.float().split(2, -1)
    center = (p + .35 * wh * delta[..., :2].float().tanh()).clamp(1e-5, 1 - 1e-5)
    half = .5 * (wh * (.60 * delta[..., 2:].float().tanh()).exp()).clamp_min(2e-5)
    lo, hi = (center - half).clamp_min(0), (center + half).clamp_max(1)
    return torch.cat(((lo + hi) * .5, hi - lo), -1)


def _fetch(x: Tensor, indices: Tensor) -> Tensor:
    return x[torch.arange(x.shape[0], device=x.device)[:, None, None], indices]


@torch.no_grad()
def neighborhood(box: Tensor, src: Tensor, valid: Tensor, k: int):
    # Confidence/class aren't hard gates. Every legal row also has a self/null key.
    iou, _ = pair_iou(box.float(), box.float())
    p, wh = box.float().split(2, -1)
    dist = ((p[:, :, None] - p[:, None, :]).abs() /
            ((wh[:, :, None] + wh[:, None, :]) * .5).clamp_min(.01)).sum(-1)
    contact = valid[:, :, None] & valid[:, None, :] & ((iou >= .05) | (dist <= 2.))
    metric = iou - .12 * dist.clamp_max(10.)
    b, n = src.shape
    picks = [torch.arange(n,device=src.device)[None,:,None].expand(b,n,1)]
    masks = [torch.ones((b,n,1),dtype=torch.bool,device=src.device)]  # avoids all-masked attention
    for s in range(SOURCES):
        ok = contact & (src[:, :, None] != s) & (src[:, None, :] == s)
        v, j = metric.masked_fill(~ok, -torch.inf).topk(min(k,n), dim=-1)
        picks.append(j)
        masks.append(v.isfinite())
    idx, mask = torch.cat(picks,-1), torch.cat(masks,-1)
    dst = _fetch(box.float(), idx)
    rp, wh = box.float().split(2,-1)
    dp, dwh = dst.split(2,-1)
    relative = torch.cat(((dp-rp[:,:,None]) / wh[:,:,None].clamp_min(.01),
                          (dwh.clamp_min(1e-5)/wh[:,:,None].clamp_min(1e-5)).log(),
                          iou.gather(2,idx)[...,None]),-1).clamp(-6,6)
    return idx, mask, relative


@torch.no_grad()
def feature_arm(feature, score, label, source, valid, seen, arm):
    if arm=="REAL":
        return feature
    if arm=="GEOM":
        return torch.zeros_like(feature)
    if arm!="PERM":
        raise ValueError(f"unknown feature arm {arm}")
    result=feature.clone()
    bins=torch.bucketize(score.float(),score.new_tensor([.05,.20,.50],dtype=torch.float32),right=True)
    name=(source*CLASSES+label)*4+bins
    for b in range(feature.shape[0]):
        ok=valid[b]&seen[b]
        for code in name[b,ok].unique():
            ids=(ok&(name[b]==code)).nonzero(as_tuple=True)[0]
            if len(ids)>1:
                result[b,ids]=feature[b,ids.roll(1)]
    return result


class SetFuse(nn.Module):
    """Every detector row can seed an output. Native path is external and untouched."""
    def __init__(self, dim=64, k=8):
        super().__init__()
        self.k = k
        self.projections = nn.ModuleList(nn.Linear(256,dim,bias=False) for _ in range(SOURCES))
        self.metadata = nn.Linear(4+1+CLASSES+SOURCES+1,dim)
        self.q, self.kproj, self.v = [nn.Linear(dim,dim) for _ in range(3)]
        self.edge = nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,1))
        self.project = nn.Linear(dim,dim)
        self.norm, self.norm2 = nn.LayerNorm(dim),nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim))
        self.klass, self.delta, self.iou_head = nn.Linear(dim,CLASSES+1),nn.Linear(dim,4),nn.Linear(dim,1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, box, score, label, source, feature, valid, seen, *, relation=True):
        # Padded rows have valid=False. seen is the common exact feature join mask
        # and is identical GEOM/REAL/PERM. GEOM supplies all-zero feature vectors.
        safe_src = source.clamp(0,SOURCES-1)
        metadata = torch.cat((box.float(),score.float()[...,None],
                              F.one_hot(label.clamp(0,CLASSES-1),CLASSES),
                              F.one_hot(safe_src,SOURCES),seen[...,None]),-1).float()
        x = self.metadata(metadata)
        f = F.normalize(feature.float(),dim=-1,eps=1e-8)
        for s,p in enumerate(self.projections):
            x = x + p(f) * (seen & valid & (safe_src==s))[...,None].to(x.dtype)
        x = self.norm(x)
        idx, mask, rel = neighborhood(box,safe_src,valid,self.k)
        if not relation:
            mask = mask.clone()
            mask[...,1:] = False
        q = self.q(x)[:,:,None]
        edge_logit = (q * _fetch(self.kproj(x),idx)).sum(-1).float() / (x.shape[-1]**.5)
        edge_logit = edge_logit + self.edge(rel).squeeze(-1).float()
        attn = edge_logit.masked_fill(~mask,-torch.inf).softmax(-1)
        h = self.norm2(x + self.project((attn[...,None].to(x.dtype)*_fetch(self.v(x),idx)).sum(-2)))
        h = h + self.ff(h)
        return dict(box=refined(box,self.delta(h)), cls=self.klass(h).float(),
                    quality=self.iou_head(h).squeeze(-1).float(), valid=valid,
                    cross_mass=(attn[...,1:].sum(-1)*valid).sum()/valid.sum().clamp_min(1))


def detection_loss(out, targets):
    """True one-to-one matching. Train with legal scene-training GT only."""
    from scipy.optimize import linear_sum_assignment

    batch = out["box"].shape[0]
    labels = torch.full_like(out["valid"],CLASSES,dtype=torch.long)
    q_target = torch.zeros_like(out["quality"])
    geo_l, geo_g = out["box"].sum()*0, out["box"].sum()*0
    n = 0
    matched = []
    for b,(gt, cat) in enumerate(targets):
        ids = out["valid"][b].nonzero(as_tuple=True)[0]
        if not len(gt) or not len(ids):
            matched.append(([],[]))
            continue
        cand = out["box"][b,ids]
        with torch.no_grad():
            prob = out["cls"][b,ids].softmax(-1)
            _, giou = pair_iou(cand,gt)
            cost = 5*torch.cdist(cand,gt,p=1)+2*(1-giou)-2*prob[:,cat]
            i,j = linear_sum_assignment(cost.detach().cpu().numpy())
            i = torch.as_tensor(i,device=ids.device)
            j = torch.as_tensor(j,device=ids.device)
        pred_id = ids[i]
        labels[b,pred_id] = cat[j]
        iou, g = pair_iou(cand[i],gt[j])
        q_target[b,pred_id] = iou.diagonal().detach()
        geo_l = geo_l + F.l1_loss(cand[i],gt[j],reduction="sum")
        geo_g = geo_g + (1-g.diagonal()).sum()
        n += len(i)
        matched.append((pred_id.tolist(),j.tolist()))
    keep = out["valid"]
    if not keep.any():
        raise ValueError("empty image batch")
    weights = torch.where(labels[keep]==CLASSES,.04,1.)
    ce = F.cross_entropy(out["cls"][keep],labels[keep],reduction="none")
    qs = F.binary_cross_entropy_with_logits(out["quality"][keep],q_target[keep],reduction="none")
    cls = (ce*weights).sum()/weights.sum()
    quality = (qs*weights).sum()/weights.sum()
    return dict(loss=cls+quality+(5*geo_l+2*geo_g)/max(n,1),
                cls=cls, quality=quality, l1=geo_l/max(n,1), giou=geo_g/max(n,1),
                matches=n, pairs=matched)


def decoded(out, b, limit=100):
    valid = out["valid"][b]
    box = out["box"][b,valid]
    cls = out["cls"][b,valid].softmax(-1)
    score, label = cls[:,:CLASSES].max(-1)
    score = score*out["quality"][b,valid].sigmoid()
    ok = (score>=.001)&(cls.argmax(-1)!=CLASSES)
    order = score.argsort(descending=True,stable=True)
    i = order[ok[order]][:limit]
    return torch.cat((label[i,None],box[i],score[i,None]),-1)


def assisted(native, learned, *, enabled=True, protect=92):
    """Only margin seats compete. Never mutates input scores/geometry/order."""
    if not enabled or len(learned)==0:
        return native.clone()
    # Upstream native contract already sorted and capped. Suppress learned
    # duplicates against protected native or earlier learned winners only.
    kept = [row for row in native[:protect]]
    fresh = [False] * len(kept)
    tail = native[protect:]
    mids = torch.cat((tail,learned),0)
    for j in mids[:,-1].argsort(descending=True,stable=True).tolist():
        row, new = mids[j], j>=len(tail)
        if len(kept)>=100:
            break
        rivals = [p[1:5] for p,is_new in zip(kept,fresh)
                  if (new or is_new) and p[0].item()==row[0].item()]
        if rivals and (pair_iou(row[None,1:5],torch.stack(rivals))[0]>.70).any():
            continue
        kept.append(row)
        fresh.append(new)
    return torch.stack(kept) if kept else native[:0].clone()
