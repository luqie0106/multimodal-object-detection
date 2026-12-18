"""Independent Pre300 open-set prototype; no data loader or production entrypoint."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from der_set.setfusion import corners, pair_iou, refined

CLASSES = 12
THRESHOLDS = tuple((50 + 5 * i) / 100 for i in range(10))


class Source(IntEnum):
    D = 0
    E = 1
    R = 2
    REF = 3
    GD = 4
    RES1280 = 5
    B2 = 6


@dataclass(frozen=True)
class Bank:
    """Canonical native rows [class,cx,cy,w,h,score], never converted from another pass."""
    source: Source
    rows: Tensor
    row_id: Tensor
    query_id: Tensor
    feature: Tensor | None = None
    visual: Tensor | None = None


def bind_selected(source, rows, flat, boxes, scores, hidden, *, classes):
    """Bind *one already canonicalized native pass*, not a cross-pass fuzzy join.

    rows, boxes and scores must use the same archived postprocessor convention;
    boxes and scores here are selected native rows, hidden is indexed by raw query.
    """
    if not (torch.equal(rows[:, 1:5], boxes) and torch.equal(rows[:, 5], scores)):
        raise ValueError("candidate coordinates or scores are not from this pass")
    qi, category = flat.div(classes, rounding_mode="floor"), flat.remainder(classes)
    if not torch.equal(rows[:, 0].to(category), category) or (qi < 0).any() or (qi >= len(hidden)).any():
        raise ValueError("non-native query/class identity")
    return Bank(Source(source), rows, flat, qi, hidden[qi])


def pack(banks: Sequence[Bank], *, allow_future=False):
    """Reference/side banks can be geometry-only with explicit missing-state mask."""
    if not banks:
        raise ValueError("no image candidates")
    rows, feature, visible, sources, members, group_keys = [], [], [], [], [], []
    seen_sources = set()
    for b in sorted(banks, key=lambda z: z.source):
        if b.source in seen_sources:
            raise ValueError("combine one native pass per declared source before pack")
        seen_sources.add(b.source)
        if b.source > Source.REF and not allow_future:
            raise ValueError("typed side input is reserved, not active in V2")
        n = len(b.rows)
        cap = 100 if b.source == Source.REF else 300
        if n > cap or b.rows.shape != (n, 6) or b.rows.dtype != torch.float64:
            raise ValueError("canonical float64 rows or source count mismatch")
        if b.row_id.shape != (n,) or b.query_id.shape != (n,) or any(
            x.dtype != torch.int64 or x.device != b.rows.device for x in (b.row_id, b.query_id)
        ):
            raise ValueError("bad row/query identity")
        if len(torch.unique(b.row_id)) != n or (b.row_id < 0).any() or (b.query_id < -1).any():
            raise ValueError("duplicate or invalid row/query identity")
        r = b.rows
        cat = r[:, 0]
        if not torch.isfinite(r).all() or ((cat % 1 != 0) | (cat < 0) | (cat >= CLASSES)).any():
            raise ValueError("bad candidate class or nonfinite rows")
        corner = corners(r[:, 1:5])
        # Keep the exact supplied original, including harmless clip roundoff.
        if (r[:, 3:5] <= 0).any() or (corner < -1e-6).any() or (corner > 1+1e-6).any() or ((r[:, 5] < 0) | (r[:, 5] > 1)).any():
            raise ValueError("candidate outside normalized image / score contract")
        if b.feature is None:
            if b.visual is not None and b.visual.any():
                raise ValueError("cannot mark a missing query as real")
            f = r.new_zeros((n, 256), dtype=torch.float32)
            v = r.new_zeros((n,), dtype=torch.bool)
        else:
            f = b.feature
            v = b.visual if b.visual is not None else (b.query_id >= 0)
            if f.shape != (n, 256) or f.device != r.device or v.shape != (n,) or v.dtype != torch.bool or v.device != r.device:
                raise ValueError("query feature or mask identity mismatch")
            if (v & (b.query_id < 0)).any() or not torch.isfinite(f[v]).all():
                raise ValueError("unverified or nonfinite true query")
            f = torch.where(v[:, None], f.float(), 0.)
        rows.append(r)
        feature.append(f)
        visible.append(v)
        sources.append(torch.full_like(b.row_id, int(b.source)))
        members.append(b.row_id)
        # All selected classes from one true native query compete for one object.
        # For geometry-only rows, negative identities are unique to the source row.
        group_keys.append(torch.where(b.query_id >= 0, b.query_id, -2-b.row_id))
        if len(torch.unique(torch.stack((group_keys[-1], cat.long()), 1), dim=0)) != n:
            raise ValueError("duplicated source query/class row")
    r = torch.cat(rows)
    s = torch.cat(sources)
    m = torch.cat(members)
    q = torch.cat(group_keys)
    if not len(r):
        raise ValueError("no legal image candidates")
    _, group = torch.unique(torch.stack((s, q), 1), dim=0, return_inverse=True)
    return dict(rows=r, visible=torch.cat(visible), feature=torch.cat(feature),
                source=s, row_id=m, group=group)


@torch.no_grad()
def neighbors(box, source, *, per_source=8, block=64):
    """Documented bounded temporary B×N. No global N×N allocation."""
    n = len(box)
    p, wh = box.split(2, -1)
    src_ranges = [(source == s).nonzero().flatten() for s in source.unique(sorted=True)]
    pieces, masks = [], []
    for start in range(0, n, block):
        stop = min(n, start+block)
        current = torch.arange(start, stop, device=box.device)
        iou, _ = pair_iou(box[start:stop], box)
        dist = ((p[start:stop, None] - p[None]).abs() /
                ((wh[start:stop, None] + wh[None])*.5).clamp_min(.01)).sum(-1)
        ac = (iou >= .05) | (dist <= 2)
        affinity = (iou - .12*dist.clamp_max(10)).masked_fill(~ac, -torch.inf)
        affinity.scatter_(1, current[:, None], -torch.inf)
        ids, valid = [current[:, None]], [torch.ones_like(current[:, None], dtype=torch.bool)]
        for candidates in src_ranges:
            # Identical affinity keeps input/native row order, deterministically.
            v = affinity[:, candidates]
            j = v.argsort(dim=-1, descending=True, stable=True)[:, :per_source]
            ids.append(candidates[j])
            valid.append(v.gather(1, j).isfinite())
        pieces.append(torch.cat(ids, 1))
        masks.append(torch.cat(valid, 1))
    return torch.cat(pieces), torch.cat(masks)


def pair_fields(a, b):
    pa, wa = a.split(2, -1)
    pb, wb = b.split(2, -1)
    ac, bc = corners(a), corners(b)
    inter = (torch.minimum(ac[..., 2:], bc[..., 2:])-torch.maximum(ac[..., :2], bc[..., :2])).clamp_min(0).prod(-1)
    iou = inter / (wa.prod(-1)+wb.prod(-1)-inter).clamp_min(1e-8)
    delta = (pa-pb).abs()/((wa+wb)*.5).clamp_min(.01)
    ratio = (wa.clamp_min(1e-5).log()-wb.clamp_min(1e-5).log()).abs()
    return torch.cat((delta, ratio, iou[..., None]), -1).clamp(0, 6)


def ordered(raw):
    raw = raw.float()
    return torch.cat((raw[..., :1], raw[..., :1]-F.softplus(raw[..., 1:]).cumsum(-1)), -1)


class OpenSet(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        # Three real visual streams only; future types have not been trained.
        self.project = nn.ModuleList(nn.Linear(256, dim, bias=False) for _ in range(3))
        self.meta = nn.Linear(5+CLASSES+len(Source)+1, dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.rel = nn.Linear(5, 1)
        self.norm = nn.LayerNorm(dim)
        self.combine = nn.Linear(dim, dim)
        self.class_head = nn.Linear(dim, CLASSES+1)
        self.delta = nn.Linear(dim, 4)
        self.q_native = nn.Linear(dim, len(THRESHOLDS))
        self.q_generated = nn.Linear(dim+4, len(THRESHOLDS))
        self.duplicate = nn.Sequential(nn.Linear(dim*2+5, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        # Start ordinal logits with a shallow slope rather than saturated late bins.
        for q in (self.q_native, self.q_generated):
            nn.init.normal_(q.weight, std=.02)
            with torch.no_grad():
                q.bias[0] = 0.
                q.bias[1:] = -2.

    def forward(self, x):
        rows, source, visible = x["rows"], x["source"], x["visible"]
        b = rows[:, 1:5].float()
        meta = torch.cat((b, rows[:, 5:6].float(), F.one_hot(rows[:, 0].long(), CLASSES),
                          F.one_hot(source, len(Source)), visible[:, None]), 1).float()
        z = self.meta(meta)
        f = F.normalize(x["feature"], dim=-1, eps=1e-8)
        for i, layer in enumerate(self.project):
            z = z+layer(f)*((source == i) & visible)[:, None]
        near, valid = neighbors(b, source)
        rel = pair_fields(b[:, None], b[near])
        a = ((self.q(z)[:, None]*self.k(z)[near]).sum(-1)/z.shape[1]**.5 + self.rel(rel).squeeze(-1))
        probs = a.float().masked_fill(~valid, -torch.inf).softmax(-1)
        z = self.norm(z+self.combine((self.v(z)[near]*probs[..., None]).sum(1)))
        allowed = (source != Source.REF).nonzero().flatten()
        n = len(b)
        seed = torch.cat((torch.arange(n, device=b.device), allowed))
        generated = refined(b[allowed], self.delta(z[allowed]))
        exact = torch.cat((rows[:, 1:5], generated.to(rows.dtype)), 0)
        geom = exact.float()
        qual = torch.cat((ordered(self.q_native(z)), ordered(self.q_generated(
            torch.cat((z[allowed], generated-b[allowed]), 1)))), 0)
        kind = seed.new_zeros(len(seed))
        kind[n:] = 1
        nh, vh = neighbors(geom.detach(), source[seed])
        ij = vh[:, 1:].nonzero()
        u, v = ij[:, 0], nh[ij[:, 0], ij[:, 1]+1]
        lo, hi = torch.minimum(u,v), torch.maximum(u,v)
        # Merge directed edges into unique undirected pairs, below 32 per query on average.
        key = torch.unique(lo*len(seed)+hi)
        u, v = key//len(seed), key%len(seed)
        zz = z[seed]
        fields = torch.cat(((zz[u]-zz[v]).abs(), zz[u]*zz[v],
                            pair_fields(geom[u], geom[v])), 1)
        link = self.duplicate(fields).squeeze(-1).float()
        return dict(exact=exact, logits=self.class_head(z).float(), quality=qual, seed=seed,
                    kind=kind, generated=generated, generated_seed=allowed,
                    u=u, v=v, link=link, x=x)


def training_loss(o, gt, cls):
    """True supervised image. Unmatched but credible objects are not background."""
    x, seed = o["x"], o["seed"]
    n, h = len(x["rows"]), len(seed)
    z = o["quality"].sum()*0
    group = x["group"]
    g = int(group.max())+1
    qa = o["quality"].sigmoid()
    with torch.no_grad():
        owner = seed.new_full((n,), -1)
        bg = torch.ones_like(owner, dtype=torch.bool)
        match_i = match_j = seed.new_empty((0,))
        iou_target = qa.new_zeros((h,))
        if len(gt):
            boxes = o["exact"].float()
            iou, giou = pair_iou(boxes, gt)
            raw = iou[:n]
            two = raw.topk(min(2, len(gt)), dim=-1)
            diff = two.values[:, 0] - (two.values[:, 1] if len(gt)>1 else 0.)
            credible = (two.values[:, 0] >= .50) & (diff >= .05)
            owner[credible] = two.indices[credible, 0]
            bg = raw.max(1).values < .50
            class_cost = -2*o["logits"].softmax(-1)[seed][:, cls]
            costs = 5*torch.cdist(boxes, gt,p=1) + 2*(1-giou) + class_cost
            group_h = group[seed, None].expand(-1, len(gt))
            reduced = costs.new_full((g,len(gt)), torch.inf)
            reduced.scatter_reduce_(0,group_h,costs,reduce="amin",include_self=True)
            a, b = linear_sum_assignment(reduced.detach().cpu().numpy())
            a, match_j = seed.new_tensor(a), seed.new_tensor(b)
            # One deterministic hypothesis determines the supervised seed in a matched group.
            hs = costs[:,match_j].masked_fill(group[seed,None]!=a[None],torch.inf).argmin(0)
            match_i = seed[hs]
            owner[match_i] = match_j
            witnessed = owner[seed] >= 0
            iou_target[witnessed] = iou[witnessed, owner[seed[witnessed]]]
        qc = ((iou_target[:,None]-qa.new_tensor(THRESHOLDS))/.04 + .5).clamp(0,1)
    y = owner.new_full((n,), CLASSES)
    pos = owner >= 0
    y[pos] = cls[owner[pos]]
    active = pos | bg
    sw = pos.float() + .04*(~pos & bg).float()
    ce = (F.cross_entropy(o["logits"],y,reduction="none")*sw).sum()/sw.sum().clamp_min(1.)
    quality = (F.binary_cross_entropy_with_logits(o["quality"],qc,reduction="none").mean(1)*sw[seed]).sum()/sw[seed].sum().clamp_min(1.)
    ref_to_gen = owner.new_full((n,),-1)
    ref_to_gen[o["generated_seed"]] = torch.arange(len(o["generated"]),device=seed.device)
    mk = ref_to_gen[match_i] >= 0
    gen_idx, gen_gt = ref_to_gen[match_i[mk]], match_j[mk]
    # A REF winner does not starve the new geometry branch: a unique credible
    # native owner may supply regression only, never an extra set representative.
    if (~mk).any() and len(o["generated_seed"]):
        nt = o["generated_seed"]
        pending = match_j[~mk]
        with torch.no_grad():
            geo = raw[nt][:,pending].masked_fill(owner[nt,None] != pending[None], -torch.inf)
            value, idx = geo.max(0)
            eligible = value >= .50
        gen_idx = torch.cat((gen_idx,idx[eligible]))
        gen_gt = torch.cat((gen_gt,pending[eligible]))
    ga, gb = o["generated"][gen_idx], gt[gen_gt]
    denom = max(1,len(gen_idx))
    l1 = F.l1_loss(ga,gb,reduction="sum")/denom
    gg = (1-pair_iou(ga,gb)[1].diagonal()).sum()/denom
    u,v = o["u"],o["v"]
    uo,vo = owner[seed[u]], owner[seed[v]]
    known = (uo>=0)&(vo>=0)&(iou_target[u]>=.5)&(iou_target[v]>=.5)
    same = known & (uo==vo)
    different = known & (uo!=vo)
    lp = F.softplus(-o["link"][same]).mean() if same.any() else z
    ln = F.softplus(o["link"][different]).mean() if different.any() else z
    link = (lp+ln)/max(1,int(same.any())+int(different.any()))
    # Sparse same-instance ranking; candidate quality is not its native class score.
    # Always include the raw/new pair of every owned seed to expose coordinate competition.
    s0 = o["generated_seed"]
    v0 = torch.arange(n,h,device=seed.device)
    u = torch.cat((u[same],s0[owner[s0]>=0]))
    v = torch.cat((v[same],v0[owner[s0]>=0]))
    p = o["logits"].softmax(-1)[seed,y[seed]]
    score = (p*qa.mean(1)).clamp_min(1e-6)
    gap = qc[u].mean(1)-qc[v].mean(1)
    select = gap.abs() >= .099
    raw = x["rows"][:,5].float()[seed]
    inverted = ((raw[u]-raw[v])*gap)<0
    w = gap.abs()*(1+inverted.float())
    rank = (F.softplus(-gap[select].sign()*(score[u[select]].log()-score[v[select]].log()))*w[select]).sum()/w[select].sum().clamp_min(1e-6)
    return dict(loss=ce+quality+5*l1+2*gg+.5*link+.5*rank,ce=ce,quality=quality,giou=gg,l1=l1,
                link=link,rank=rank,match=len(match_i),credible=int(pos.sum()),
                same=int(same.sum()),different=int(different.sum()),rank_pairs=int(select.sum()),
                rank_hard=int((select&inverted).sum()),owner=owner,active=active)


@torch.no_grad()
def export(o, baseline, *, enabled=True):
    """One 100-seat competition; disabled returns caller's original object unchanged."""
    if not enabled:
        return baseline, {"passthrough":True}
    seed, kind, x = o["seed"],o["kind"],o["x"]
    g = x["group"][seed]
    probs = o["logits"].softmax(-1)
    score, cls = probs[:,:CLASSES].max(-1)
    score = score[seed]*o["quality"].sigmoid().mean(-1)
    rank = torch.arange(len(seed),device=seed.device)
    rank = rank[((seed+kind)%2).argsort(stable=True)]
    rank = rank[score[rank].argsort(descending=True,stable=True)]
    # Background competes through class probability mass; no separate argmax veto
    # can discard a modest class probability with a strongly supported location.
    rank = rank[score[rank] >= .001]
    u,v,p = o["u"],o["v"],o["link"].sigmoid()
    adjacency = {}
    for i,j in torch.stack((u[p>=.5],v[p>=.5]),1).cpu().tolist():
        adjacency.setdefault(i,set()).add(j)
        adjacency.setdefault(j,set()).add(i)
    exact = o["exact"]
    identity = torch.cat((cls[seed,None].to(exact.dtype),exact),1).cpu().tolist()
    groups = g.cpu().tolist()
    selected, seats, duplicates = [],set(),set()
    boxed = set()
    c_group = c_duplicate = c_exact = 0
    for i in rank.cpu().tolist():
        if groups[i] in seats:
            c_group += 1
            continue
        if tuple(identity[i]) in boxed:
            c_exact += 1
            continue
        if i in duplicates:
            c_duplicate += 1
            continue
        selected.append(i)
        seats.add(groups[i])
        boxed.add(tuple(identity[i]))
        duplicates.update(adjacency.get(i,()))
        if len(selected)==100:
            break
    selected = seed.new_tensor(selected)
    ss = seed[selected]
    rows = torch.cat((cls[ss,None].to(exact.dtype),exact[selected],score[selected,None].to(exact.dtype)),1)
    return rows, dict(passthrough=False,selected=selected,seed=ss,kind=kind[selected],
                      source=x["source"][ss],row_id=x["row_id"][ss], same_group=c_group,
                      learned_duplicate=c_duplicate, exact_duplicate=c_exact)
