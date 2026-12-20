"""Round7 CPU prototype: local final-query retargeting; no model, queue or GPU entry."""
from collections import Counter
from contextlib import contextmanager

import numpy as np
from scipy.optimize import linear_sum_assignment


def _req(ok, message):
    if not ok:
        raise ValueError(message)


def _mapping(pair):
    x, y = (p.detach().cpu().numpy() for p in pair)
    r = {int(q): int(g) for q, g in zip(x, y)}
    _req(len(r) == len(x) == len(y), 'query capacity')
    return r


def _torch_pair(template, bank):
    q, g = template
    rows = sorted(bank.items())
    return (q.new_tensor([x for x, _ in rows]), g.new_tensor([y for _, y in rows]))


def reserve_one(cost, refs, gt, marked, last, stock_go):
    """Return final one-to-one, final geometry union, and old/new own query lineage.

    Never modify stock GO as used by any auxiliary. Restrict reassignment to
    stock final positive slots which GO also assigns to that same GT. Other
    GO-owned queries (including aux-only) are not available to steal.
    """
    import torch
    final = _mapping(last)
    union = _mapping(stock_go)
    G = len(gt)
    Q = len(refs)
    _req(len(final) == G and set(final.values()) == set(range(G)), 'stock final positive count not one-to-one/full')
    _req(all(0 <= q < Q and 0 <= g < G for q, g in union.items()), 'GO lineage bounds')
    _req(marked.shape == (G,) and marked.dtype == torch.bool, 'GT aligned mask')
    if not bool(marked.any()):
        return last, stock_go, []
    C = cost.detach().cpu().numpy().astype(np.float64)
    r = refs.detach().cpu().numpy().astype(np.float64)
    b = gt.detach().cpu().numpy().astype(np.float64)
    _req(C.shape == (Q, G) and r.shape == (Q, 4) and b.shape == (G, 4), 'shape at native entry')
    _req(np.isfinite(C).all() and np.isfinite(r).all() and np.isfinite(b).all() and np.all(b[:, 2:] > 0), 'finite legal native entry')
    inside = (np.abs(r[:, None, :2] - b[None, :, :2]) <= b[None, :, 2:]/2.).all(axis=2)
    draw = marked.detach().cpu().tolist()
    old = {g: q for q, g in final.items() if draw[g] and union.get(q) == g and not inside[q,g]}
    if not old:
        return last, stock_go, []
    cols = sorted(old)
    allowed = sorted((set(range(Q)) - set(union) - set(final)) | set(old.values()))
    eligible = inside[np.ix_(allowed, cols)].copy()
    row = {q:i for i,q in enumerate(allowed)}
    sub = C[np.ix_(allowed,cols)].copy()
    # No forcing unrelated edges: otherwise only original edges or actual own-box support.
    legal = eligible.copy()
    for i,g in enumerate(cols):
        legal[row[old[g]],i] = True
    # Lexicographic: any one additional supported edge dominates total
    # floating original cost across the entire mutable block.
    scale = 1. + 2. * len(cols) * float(np.maximum(np.abs(sub),0).max())
    solved = sub + (~eligible)*scale
    solved[~legal] = np.inf
    rr, cc = linear_sum_assignment(solved)
    _req(len(cc)==len(cols) and len(set(rr))==len(cols) and np.isfinite(solved[rr,cc]).all(), 'lost original feasible edges')
    if not eligible[rr,cc].any():
        return last, stock_go, []  # ordering, identities and objects exactly stock.
    new = {cols[j]: allowed[i] for i,j in zip(rr,cc)}
    f2 = {q:g for q,g in final.items() if g not in old}
    u2 = {q:g for q,g in union.items() if q not in old.values()}
    for g,q in new.items():
        f2[q] = u2[q] = g
    _req(len(f2)==len(final) and len(u2)==len(union)
         and Counter(f2.values())==Counter(final.values()) and Counter(u2.values())==Counter(union.values()),
         'lost positives/class/GO multiplicity')
    _req(all(f2.get(q)==g for q,g in final.items() if g not in old)
         and all(u2.get(q)==g for q,g in union.items() if q not in old.values()), 'protected native pair stolen')
    change = [(g,old[g],q,bool(inside[q,g])) for g,q in sorted(new.items()) if q!=old[g]]
    return _torch_pair(last, f2), _torch_pair(stock_go, u2), change


@contextmanager
def _patch_instance(obj, key, repl):
    has = key in obj.__dict__
    prev = obj.__dict__.get(key)
    setattr(obj,key,repl)
    try:
        yield
    finally:
        if has:
            setattr(obj,key,prev)
        else:
            delattr(obj,key)


def final_only(crit, outputs, targets, marks):
    """Use the real stock criterion then replace only its final loss entries.

    Tensors for unmarked/zero-transfer behavior follow the exact stock path.
    The closure operates only on a private single training process criterion.
    """
    import torch
    from engine.misc.dist_utils import get_world_size,is_dist_available_and_initialized

    _req(len(marks)==len(targets) and all(x.shape==v['labels'].shape and x.dtype==torch.bool
                                        for x,v in zip(marks,targets)), 'missing annotation ID alignment')
    if not any(bool(m.any()) for m in marks):
        return crit(outputs,targets), [[] for _ in targets]
    _req(crit.use_uni_set and crit.training and tuple(crit.losses)==('mal','boxes','local')
         and 'teacher_corners' not in outputs and 'is_dn' not in outputs, 'wrong H2-X criterion scope')
    _req(not is_dist_available_and_initialized() and get_world_size()==1, 'exact single process only')
    _req(outputs['ref_points'].shape==outputs['pred_boxes'].shape and
         outputs['pred_logits'].shape[-2:]==(300,12), 'not ordinary post-DN native query rows')
    capture={}
    solve0=crit.matcher._solve
    go0=crit._get_go_indices

    def solve(c,sizes,nq):
        result=solve0(c,sizes,nq)
        if 'cost' not in capture:
            capture.update(cost=c.detach(),last=result,sizes=tuple(sizes),shape=nq)
        return result

    def go(last,aux):
        _req('go' not in capture and last is capture.get('last'), 'captured solve was not true main Hungarian')
        ans=go0(last,aux)
        capture['go']=ans
        return ans

    with _patch_instance(crit.matcher,'_solve',solve), _patch_instance(crit,'_get_go_indices',go):
        stock=crit(outputs,targets)
    _req('go' in capture and capture['sizes']==tuple(len(t['boxes']) for t in targets), 'no native stock match/GO capture')
    q0,qg,trace=[],[],[]
    off=0
    for i,G in enumerate(capture['sizes']):
        a,b,log=reserve_one(capture['cost'][i,:,off:off+G],outputs['ref_points'][i],targets[i]['boxes'],
                            marks[i],capture['last'][i],capture['go'][i])
        off+=G;q0.append(a);qg.append(b);trace.append(log)
    if not any(trace):
        return stock, trace
    _req(off==capture['cost'].shape[2], 'cost slices differ')
    box_total=float(max(1,sum(capture['sizes'])))
    go_total=float(max(1,sum(len(x[0]) for x in capture['go'])))
    # Stock graph holds its own populated GO-based FGL variables, independently
    # of these temporary new references; restore exact stock caches afterwards.
    keys=('fgl_targets','fgl_targets_dn','own_targets','own_targets_dn','num_pos','num_neg')
    saved={k:getattr(crit,k) for k in keys}
    repl={}
    try:
        crit._clear_cache()
        for key in crit.losses:
            idx=q0 if key=='mal' else qg
            norm=box_total if key=='mal' else go_total
            meta=crit.get_loss_meta_info(key,outputs,targets,idx)
            L=crit.get_loss(key,outputs,targets,idx,norm,**meta)
            repl.update({k:v*crit.weight_dict[k] for k,v in L.items() if k in crit.weight_dict})
    finally:
        for k,v in saved.items():
            setattr(crit,k,v)
    _req(set(repl)=={'loss_mal','loss_bbox','loss_giou','loss_fgl'}
         and set(repl)<=stock.keys() and all(torch.isfinite(v).all() for v in repl.values()),
         'final paths changed or invalid, no hidden aux/enc/DN changes')
    return {k:repl.get(k,v) for k,v in stock.items()}, trace
