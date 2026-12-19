"""Lineage trace only. No GT, scoring, WBF implementation swap, or device here."""
from collections import defaultdict
from dataclasses import replace


def clipped(box):
    return tuple(max(0., min(1., x)) for x in box.xyxy)


def source_signatures(per, lineage, weights):
    lookup = []
    for rows, ids, w in zip(per, lineage, weights, strict=True):
        d = defaultdict(list)
        for box, sid in zip(rows, ids, strict=True):
            key = (box.category, box.confidence*w, *clipped(box))
            d[key].append(sid)
        lookup.append(d)
    return lookup


def paired_lineage(core, per, base_lineage, stem, above_cutoff):
    """Trace using the already archived WBF algorithm branch, verify final S0 outside."""
    np = core.np
    fused, memberships = core.trace(per, .75)
    lookup = source_signatures(per, base_lineage, core.ww.tolist())
    members = []
    for m in memberships:
        keys = []
        for r in m:
            i = int(r[3])
            key = (int(r[0]), float(r[1]), *map(float, r[4:8]))
            ids = lookup[i].get(key)
            if not ids:
                raise ValueError("unbound original WBF row")
            keys.append(tuple((i, k) for k in ids))
        members.append(tuple(keys))
    pool,kinds = core.make_pool(fused,core.c4[stem],core.best[stem],sum(core.ww),core.cfg['best_weight'])
    u = np.clip(core.heads[core.fold[stem]].predict(core.pool_features(
        pool,per[core.ix['R6']],per[core.ix['R7']],kinds,'TransferExpanded')),.001,1.)
    if not np.isfinite(u).all():
        raise ValueError("nonfinite frozen credit")
    credit = [replace(box,confidence=float(np.sqrt(box.confidence*v))) for box,v in zip(pool,u,strict=True)]
    supp = core.nms(credit,.9)
    elig = above_cutoff(supp)
    final = core.submit(supp,0)
    owner = {id(b):i for i,b in enumerate(fused)}
    pool_owners = [owner[id(b)] if int(k)==0 else -int(k) for b,k in zip(pool,kinds,strict=True)]
    rank = {id(b):i for i,b in enumerate(credit)}
    if any(id(b) not in rank for xs in (supp,elig,final) for b in xs):
        raise ValueError("deletion path stripped row identity")
    return {'fused':fused,'m':members,'mr':memberships,'pool':pool,'pool_owners':pool_owners,
            'rank':rank,'head_u':[float(x) for x in u],'credit':credit,'nms':supp,'eligible':elig,'final':final}


def flags(boxes, gt, np, thresholds):
    """Same-class GT coverage only; operation does not emulate matchmaking."""
    targets = np.array([g.xyxy for g in gt], dtype='float64').reshape(-1,4)
    if not boxes or not gt:
        return np.zeros((len(gt),len(thresholds)),dtype=bool), np.zeros(len(gt))
    coords = np.array([p.xyxy for p in boxes],dtype='float64')
    inter = (np.minimum(coords[:,None,2:],targets[None,:,2:])-
             np.maximum(coords[:,None,:2],targets[None,:,:2])).clip(min=0).prod(axis=2)
    area = (coords[:,2]-coords[:,0])*(coords[:,3]-coords[:,1])
    gt_area = (targets[:,2]-targets[:,0])*(targets[:,3]-targets[:,1])
    union = area[:,None]+gt_area[None,:]-inter
    ov = np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
    ov[np.array([b.category for b in boxes])[:,None]!=np.array([g.category for g in gt])[None,:]]=0.
    best = ov.max(axis=0)
    return best[:,None]>=np.array(thresholds)[None,:], best


def exact_image_winners(rows, gt, thresh, scorer_iou):
    """Equivalent to E05's within-image subsequence of its global class ranking."""
    targets = {c:[i for i,g in enumerate(gt) if g.category==c] for c in {g.category for g in gt}}
    used = set()
    for p in sorted(rows, key=lambda b:-b.confidence):
        candidates = sorted(((i,scorer_iou(p.xyxy,gt[i].xyxy)) for i in targets.get(p.category, ())),
                            key=lambda pair:-pair[1])
        pick=next((i for i,ov in candidates if ov>=thresh and i not in used),None)
        if pick is not None:used.add(pick)
    return used


def one_member_tuple(ms):
    if any(len(c)!=1 for c in ms):
        return None
    return tuple(sorted(x[0] for x in ms))


def fixed_member_coordinates(core, n, f, i, j, l_slot):
    """Pure observed-coordinate diagnostic at native member order/weights; no new arm."""
    before=n['m'][i]
    after=f['m'][j]
    if one_member_tuple(before) is None or one_member_tuple(before)!=one_member_tuple(after):
        raise ValueError("fixed-members diagnostic requested on differing members")
    full={a[0]:row for a,row in zip(after,f['mr'][j],strict=True)}
    native=n['mr'][i]
    mixed=[]
    for a,r in zip(before,native,strict=True):
        row=r.copy()
        if a[0][0]==l_slot:
            row[4:8]=full[a[0]][4:8]
        mixed.append(row)
    vals=(mixed[0] if len(mixed)==1 else core.W.get_weighted_box(mixed,'avg'))[4:8]
    x,y,X,Y=vals
    return core.Box(n['fused'][i].category,((x+X)/2,(y+Y)/2,X-x,Y-y),n['fused'][i].confidence)
