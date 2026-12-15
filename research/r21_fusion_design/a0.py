"""R21-A0 exact fixed-seat geometry utility; B700 only."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path.cwd()
R20 = ROOT / "runs/research/r20-lgf-20261215a"
OUT = ROOT / "runs/research/r21-a0-20261215"
sys.path.insert(0, str(R20 / "src"))
from clusters import Domain, Prepared, box_at, scores, write, read, sha
from e05_competition_eval import CLASSES, IOU_THRESHOLDS as T, iou, score_competition, top_predictions, valid_box
import numpy as np

Q = np.arange(101)
SCALE = 100 / (len(CLASSES) * len(T))
R20_REF = (R20 / "results/D1_W0.npz", R20 / "results/D1_W1.npz", R20 / "results/D1_W0-med.npz")
MOS = ("A0", "TP", "X0")

def ap_tp(tp, n):
    """Same strict > AP101 as the contest scorer, from a TP bit sequence."""
    k = np.arange(1, np.count_nonzero(tp) + 1)
    p = np.r_[np.maximum.accumulate((k / (np.flatnonzero(tp) + 1))[::-1])[::-1], 0.]
    return p[np.minimum(Q * n // 100, len(k))].mean() if n else 0.

def ap_prefix(tp_prefix, n):
    if not n:
        return 0.
    hit = np.searchsorted(100 * tp_prefix, Q * n, side="right")
    p = tp_prefix / np.arange(1, len(tp_prefix) + 1)
    envelope = np.r_[np.maximum.accumulate(p[::-1])[::-1], 0.]
    return envelope[hit].mean()

def ovs(box, truth):
    # Python's stable rank preserves the official first GT on an IoU tie.
    return tuple(sorted(enumerate([iou(box, g) for g in truth]), key=lambda z: -z[1]))

def assign(table, threshold, truth_count, start=0, orig=None):
    out = np.full(len(table), -1, dtype=np.int16) if orig is None else orig.copy()
    used = set() if orig is None else set(int(x) for x in orig[:start] if x >= 0)
    if not truth_count:
        return out
    for j in range(start, len(table)):
        out[j] = -1
        for gt, q in table[j]:
            if q < threshold:
                break
            if gt not in used:
                used.add(gt)
                out[j] = gt
                break
    return out

@dataclass
class Group:
    stem: str
    cat: int
    rows: list
    truth: list
    table: tuple
    base: np.ndarray
    offset: np.ndarray = None

@dataclass
class Action:
    group: int
    row: int
    box: object
    x: list
    x0: int
    changes: list
    kinds: tuple
    ranked_tie: bool
    raw_score_weight: float

def group_data(d):
    by_image_class = defaultdict(list)
    r20_map = {(r.stem, r.row): r for r in d.multi}
    out = []
    for stem, boxes in d.ref.items():
        assert top_predictions(boxes) == boxes, stem
        for j, b in enumerate(boxes):
            by_image_class[stem, b.category].append((j, b))
        # Groups with GT but no predictions still contribute their GT to the denominator.
    for (s, c), rows in by_image_class.items():
        truth = [b.xyxy for b in d.gt[s] if b.category == c]
        table = tuple(ovs(b.xyxy, truth) for _, b in rows)
        base = np.stack([assign(table, t, len(truth)) for t in T])
        out.append(Group(s, c, rows, truth, table, base))
    return out, r20_map

def features(mem, k, xyxy, ref):
    lo = np.array(ref.xyxy)
    wh = lo[2:] - lo[:2]
    scale = np.tile(wh, 2)
    bb = np.array(xyxy)
    delta = (bb-lo)/scale
    family = mem[:, 3].astype(int)
    f = family[k]
    m = mem[:, 1]
    native = m / mem[:, 2]
    one = (np.arange(3) == f).astype(float)
    a = list(one) + list(np.bincount(family, minlength=3))
    a += [float(native[k]), int((native > native[k]).sum()) + 1, float(m[k]), ref.confidence]
    a += list(np.log(wh)) + [float(np.linalg.norm(delta)), float(np.any((mem[k,4:] == 0) | (mem[k,4:] == 1)))]
    a += list(one * native[k])
    w = len(a)
    other = family != f
    if other.any():
        om, ob = m[other], mem[other, 4:]
        cent = np.average(ob, axis=0, weights=om)
        rel = (bb - cent) / scale
        disp = np.sqrt(np.average((ob-cent)**2, axis=0, weights=om)) / scale
        rels = [iou(bb, cent), *rel, *disp, 0.]
    else:
        rels = [0.] * 9 + [1.]
    return a + list(delta) + list(abs(delta)) + rels, w

def make_actions(d, groups, multi):
    all_actions = []
    ids = defaultdict(list)
    candidates = {}
    bounds = [np.cumsum(g.base >= 0, axis=1) for g in groups]
    bad = duplicates = 0
    for gid, g in enumerate(groups):
        counts = Counter(b.confidence for _, b in g.rows)
        for j, (row, ref) in enumerate(g.rows):
            m = multi.get((g.stem, row))
            if m is None:
                continue
            seen = {ref.xyxy}
            strongest = None
            # Stable source order is the published WBF trace order.
            for k, v in enumerate(m.a):
                xy = tuple(map(float, v[4:]))
                if not np.isfinite(xy).all() or not (0 <= xy[0] < xy[2] <= 1 and 0 <= xy[1] < xy[3] <= 1):
                    bad += 1
                    continue
                b = box_at(ref, xy)
                assert valid_box(b)
                if strongest is None or v[1] > strongest[0]:
                    strongest = (v[1], b)
                if b.xyxy in seen:
                    duplicates += 1
                    continue
                seen.add(b.xyxy)
                z = list(g.table)
                z[j] = ovs(b.xyxy, g.truth)
                changes, kinds = [], set()
                for h, t in enumerate(T):
                    st = g.base[h]
                    used = set(int(x) for x in st[:j] if x >= 0)
                    cur = next((idx for idx, q in z[j] if q >= t and idx not in used), -1)
                    if cur == st[j]:
                        changes.append(None)
                        continue
                    nxt = assign(z, t, len(g.truth), j, st)
                    before, after = st >= 0, nxt >= 0
                    changed = np.flatnonzero(before != after)
                    if before[j] != after[j]:
                        kinds.add("own_tp")
                    if np.any(changed > j):
                        kinds.add("later_tp")
                    if not len(changed):
                        kinds.add("identity_only")
                        changes.append(None)
                        continue
                    changes.append((changed, after[changed]))
                    np.maximum(bounds[gid][h], np.cumsum(after), out=bounds[gid][h])
                x, nx = features(m.a, k, b.xyxy, ref)
                idx = len(all_actions)
                all_actions.append(Action(gid, row, b, x, nx, changes, tuple(sorted(kinds)), counts[ref.confidence]>1, float(v[1])))
                ids[gid].append(idx)
            if strongest is not None:
                candidates[g.stem, row] = strongest[1]
    return all_actions, ids, bounds, candidates, dict(invalid=bad, duplicates=duplicates)

class Fold:
    def __init__(self, d, groups, fold=None):
        self.stems = [s for s in d.stems if fold is None or d.fold[s] != fold]
        self.included = set(self.stems)
        self.truth = {s: d.gt[s] for s in self.stems}
        self.ref = {s: d.ref[s] for s in self.stems}
        self.n = np.bincount([b.category for v in self.truth.values() for b in v], minlength=len(CLASSES))
        self.ranks = [None] * len(groups)
        entries = [[] for _ in CLASSES]
        for i, g in enumerate(groups):
            if g.stem in self.included:
                self.ranks[i] = np.empty(len(g.rows), dtype=np.int32)
                for j, (row, b) in enumerate(g.rows):
                    entries[g.cat].append((b.confidence, i, j))
        self.base = []
        for ranked in entries:
            ordered = sorted(ranked, key=lambda r: -r[0])
            base = np.empty((len(T), len(ordered)), dtype=bool)
            for pos, (_, gid, row) in enumerate(ordered):
                self.ranks[gid][row] = pos
                base[:, pos] = groups[gid].base[:,row] >= 0
            self.base.append(base)
        self.ap = np.array([[ap_tp(rows, n) for rows in base] for base, n in zip(self.base, self.n)])

    def label(self, groups, a):
        c = groups[a.group].cat
        delta = np.zeros(len(T))
        d_tp = 0
        for t, ch in enumerate(a.changes):
            if ch is None:
                continue
            jj, is_tp = ch
            p = self.ranks[a.group][jj]
            old = self.base[c][t]
            d_tp += int(np.count_nonzero(is_tp) - np.count_nonzero(old[p]))
            new = old.copy()
            new[p] = is_tp
            delta[t] = ap_tp(new, self.n[c]) - self.ap[c,t]
        return delta, (SCALE*d_tp/self.n[c] if self.n[c] else 0.)

def read_ap(metrics):
    return np.array([[metrics["per_class"][c]["by_iou"][f"{t:.2f}"] for t in T] for c in CLASSES])

def parity(d, groups, actions, table):
    eligible = [i for i,a in enumerate(actions) if groups[a.group].stem in table.included]
    sample = []
    for p in (lambda a: not any(ch is not None for ch in a.changes),
              lambda a: "later_tp" in a.kinds, lambda a: "identity_only" in a.kinds,
              lambda a: a.ranked_tie):
        i = next((i for i in eligible if p(actions[i]) and i not in sample), None)
        if i is not None:
            sample.append(i)
    sample += [i for i in eligible if i not in sample][:20-len(sample)]
    base = read_ap(score_competition(table.truth, table.ref))
    err = float(abs(base-table.ap).max())
    seen = Counter()
    receipt = []
    for i in sorted(sample):
        a = actions[i]
        g = groups[a.group]
        z = dict(table.ref)
        z[g.stem] = list(z[g.stem])
        z[g.stem][a.row] = a.box
        alt = read_ap(score_competition(table.truth, z))
        want = alt-base
        have = np.zeros_like(want)
        have[g.cat] = table.label(groups,a)[0]
        err = max(err, float(abs(want-have).max()))
        seen.update(a.kinds)
        seen["exact_ap_unchanged"] += int(not np.any(want))
        seen["same_image_class_conf_tie"] += a.ranked_tie
        receipt.append(dict(action_index=i, kinds=a.kinds, max_abs_error=float(abs(want-have).max())))
    assert len(sample)==20 and err<=1e-12, (len(sample),err)
    return dict(n=len(sample), error=err, coverage=dict(seen), cases=receipt)

def upper_bound(d, groups, bounds, table):
    delta = [np.zeros_like(a, dtype=np.int16) for a in table.base]
    for i, g in enumerate(groups):
        delta[g.cat][:,table.ranks[i]] = np.diff(bounds[i], axis=1, prepend=0)
    upper = np.array([[ap_prefix(np.cumsum(t), n) for t in v] for v,n in zip(delta,table.n)])
    assert (upper + 1e-12 >= table.ap).all()
    return dict(upper_ap=(100*upper.mean(axis=0)).tolist(),
                delta_pp=float(100*(upper-table.ap).mean()))

def train(x, y, w):
    # Unweighted fold-only feature scaling; the objective weights each cluster equally.
    center = x.mean(axis=0)
    std = x.std(axis=0)
    keep = std > 0
    xx = (x[:,keep] - center[keep]) / std[keep]
    mw = w.sum()
    xc = (xx.T @ w) / mw
    yc = float(y @ w / mw)
    xx -= xc
    u = xx * w[:,None]
    coef = np.linalg.solve(xx.T @ u / mw + 1e-3 * np.eye(keep.sum()), (y-yc) @ u / mw)
    return center, std, keep, xc, yc, coef

def predict(x, fit):
    c,s,k,xc,yc,b = fit
    return yc + ((x[:,k]-c[k])/s[k] - xc) @ b

def select(ks, predictions, ids, actions):
    ret = {}
    for gid in ks:
        ax = ids[gid]
        p = predictions[ax]
        j = np.argmax(p)
        if p[j] > 0 and np.count_nonzero(p == p[j]) == 1:
            ret[gid] = (ax[j], float(p[j]))
    return ret

def geometry(d, groups, actions, chosen, strongest=None):
    out = {s: list(r) for s,r in d.ref.items()}
    for gid, (i, _) in chosen.items():
        a = actions[i]
        stem = groups[gid].stem
        out[stem][a.row] = a.box if strongest is None else strongest[stem, a.row]
    return out

def contrast(a, b, qa, qb):
    d = np.array(a["ap"]) - np.array(b["ap"])
    ds = qa - qb
    return dict(delta_pp=d.tolist(), ci95_pp=np.quantile(ds,[.025,.975],axis=0).T.tolist(),
                folded_delta_pp={f"fold{k}": (np.array(a["strata"][f"fold{k}"])-b["strata"][f"fold{k}"]).tolist() for k in range(5)})

def diagnostics(d, groups, pred, base_scores, jack=True):
    if jack:
        p = Prepared(pred, d.gt, d.stems)
        u = np.ones(len(d.stems), dtype=int)
        changes = np.array([100*p.evaluate(u-v).mean()-r for v,r in base_scores["scene_baselines"]])
    else:
        changes = np.zeros(0)
    box_count = 0
    displacements = []
    by_cls,by_scene = Counter(), Counter()
    by_cls_conf = defaultdict(Counter)
    by_scene_events = defaultdict(Counter)
    bounds = []
    for c in range(len(CLASSES)):
        ss = [b.confidence for boxes in d.ref.values() for b in boxes if b.category==c]
        bounds.append(np.quantile(ss,[.25,.5,.75]))
    for g in groups:
        gg = d.groups[g.stem]
        boxes = [pred[g.stem][j] for j,_ in g.rows]
        changed = False
        for b,(j,r) in zip(boxes,g.rows):
            assert b.category==r.category and b.confidence==r.confidence
            if b.xyxy != r.xyxy:
                changed = True
                box_count += 1
                by_cls[CLASSES[g.cat]] += 1
                by_scene[gg] += 1
                w,h = r.xywh[2:]
                displacements.append(float(np.linalg.norm((np.asarray(b.xyxy)-r.xyxy)/[w,h,w,h])))
        if not changed:
            continue
        tab = tuple(ovs(b.xyxy, g.truth) for b in boxes)
        for h,t in enumerate(T):
            key0 = f"{t:.2f}"
            match = assign(tab,t,len(g.truth))
            before = {int(k):j for j,k in enumerate(g.base[h]) if k>=0}
            after = {int(k):j for j,k in enumerate(match) if k>=0}
            for gt in before.keys() | after.keys():
                a,b = before.get(gt),after.get(gt)
                if a == b:
                    continue
                ev = "gain" if a is None else ("loss" if b is None else "winner_changed")
                rank = b if b is not None else a
                score = g.rows[rank][1].confidence
                quartile = int(np.searchsorted(bounds[g.cat],score,side="right")) + 1
                by_cls_conf[(key0,CLASSES[g.cat],quartile)][ev] += 1
                by_scene_events[(key0,gg)][ev] += 1
    return dict(edited=box_count, edit_fraction_of_rows=box_count/len(d.rows), edits_by_class=dict(by_cls),
                edits_by_scene=dict(by_scene), normalized_displacement=np.quantile(displacements,[0,.5,.95,1.]).tolist() if displacements else [0.]*4,
                events_by_class_quantile=[dict(threshold=t,cat=c,quartile=q,**dict(v)) for (t,c,q),v in sorted(by_cls_conf.items())],
                events_by_scene=[dict(threshold=t, scene=s, **dict(v)) for (t,s),v in sorted(by_scene_events.items())],
                jackknife_delta_pp=changes.tolist())

def run():
    p0,w0 = time.process_time(),time.monotonic()
    print("START B700 only",flush=True)
    d = Domain("B")
    groups,multi = group_data(d)
    print("B loaded",d.info["images"],len(groups),len(multi),time.process_time()-p0,flush=True)
    actions,ids,bounds,raw,menu = make_actions(d,groups,multi)
    print("actions",len(actions),menu,time.process_time()-p0,flush=True)
    first = Fold(d,groups,0)
    check = parity(d,groups,actions,first)
    whole = Fold(d,groups)
    reach = upper_bound(d,groups,bounds,whole)
    # Fixed count sample only for a conservative timing extrapolation; no metrics inspected.
    ii = [i for i,a in enumerate(actions) if groups[a.group].stem in first.included]
    t = time.process_time()
    for i in ii[::max(1,len(ii)//500)]:
        first.label(groups,actions[i])
    sample_count = len(ii[::max(1,len(ii)//500)])
    cpu_elapsed = time.process_time()-p0
    projection = (time.process_time()-t)*len(actions)*4/sample_count
    allowed_cpu = float(os.environ["R21_CPU_AVAILABLE"])
    projected = cpu_elapsed + 1.2*(projection+180)
    check.update(cpu_seconds=cpu_elapsed, wall_seconds=time.monotonic()-w0, projected_total_core_seconds=projected,
                 simulated_label_count=sample_count, maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 admitted=projected < allowed_cpu and time.monotonic()-w0 < 360)
    write(OUT/"admission.json", {"parity":check,"action_menu":menu,"upper_bound":reach})
    print("ADMISSION",check["admitted"],"20 exact action checks",check["error"],"signed seconds",cpu_elapsed,"projection",projected,flush=True)
    if not check["admitted"]:
        raise SystemExit(77)
    if reach["delta_pp"] < .10:
        write(OUT/"result.json",dict(verdict="stop_action_space_unreachable",upper_bound=reach,menu=menu))
        return
    xx = np.asarray([a.x for a in actions], dtype=float)
    nx = actions[0].x0
    weights = np.empty(len(actions))
    seen_menus = Counter((a.group,a.row) for a in actions)
    for i,a in enumerate(actions):
        weights[i] = 1 / seen_menus[a.group,a.row]
    labels = []
    choices = {k:{} for k in MOS}
    eq = {k:{} for k in MOS}
    for fold in range(5):
        ff = first if fold==0 else Fold(d,groups,fold)
        training = np.array([i for i,a in enumerate(actions) if groups[a.group].stem in ff.included],dtype=int)
        ifit = np.empty((len(training), len(T)))
        itp = np.empty(len(training))
        for j,i in enumerate(training):
            ifit[j],itp[j] = ff.label(groups,actions[i])
        y = SCALE * ifit.sum(axis=1)
        pos_s, neg_s = defaultdict(float), defaultdict(float)
        for j,i in enumerate(training):
            scene=d.groups[groups[actions[i].group].stem]
            v=ifit[j]
            pos_s[scene]+=float(v[v>0].sum()*SCALE)
            neg_s[scene]-=float(v[v<0].sum()*SCALE)
        positive_groups = {d.groups[groups[actions[i].group].stem] for j,i in enumerate(training) if y[j]>1e-15}
        negative_groups = {d.groups[groups[actions[i].group].stem] for j,i in enumerate(training) if y[j]<-1e-15}
        labels.append(dict(fold=fold,n_training=len(training),nonzero=int((abs(y)>1e-15).sum()),
                           positive=int((y>1e-15).sum()),negative=int((y<-1e-15).sum()),
                           positive_scenes=len(positive_groups),negative_scenes=len(negative_groups),
                           positive_utility_by_threshold_pp=(SCALE*np.maximum(ifit,0).sum(axis=0)).tolist(),
                           negative_utility_by_threshold_pp=(SCALE*np.minimum(ifit,0).sum(axis=0)).tolist(),
                           top_positive_scenes=sorted(pos_s.items(),key=lambda z:-z[1])[:5],
                           top_negative_scenes=sorted(neg_s.items(),key=lambda z:-z[1])[:5],
                           support_ok=len(positive_groups)>=10 and bool(negative_groups)))
        ks = [gid for gid in ids if d.fold[groups[gid].stem]==fold]
        held = np.array([i for gid in ks for i in ids[gid]],dtype=int)
        preds = {}
        for arm, x, target in (("A0",xx,y),("TP",xx,itp),("X0",xx[:,:nx],y)):
            z = np.full(len(actions), np.nan)
            fit = train(x[training],target,weights[training])
            z[held] = predict(x[held],fit)
            preds[arm] = select(ks,z,ids,actions)
            choices[arm].update(preds[arm])
        K = min(map(len,preds.values()))
        for arm in MOS:
            eq[arm].update(sorted(preds[arm].items(),key=lambda z:-z[1][1])[:K])
        labels[-1].update(chosen={k:len(v) for k,v in preds.items()}, equal_count=K)
        print("FOLD",fold,labels[-1]["nonzero"],labels[-1]["chosen"],time.process_time()-p0,flush=True)
    classification = Counter(k for a in actions for k in a.kinds)
    classification["no_tp_bit_change"] = sum(not any(c is not None for c in a.changes) for a in actions)
    ref = d.ref
    ref_s, bs = scores(d,ref)
    r20_frozen = read(R20/"results/lgf.json")["D1"]["arms"]
    assert np.max(abs(np.asarray(ref_s["ap"])-r20_frozen["W0"]["ap"])) < 1e-9
    base_p = Prepared(ref,d.gt,d.stems)
    u = np.ones(len(d.stems), dtype=int)
    scene_ids = sorted(set(d.groups.values()))
    scene_index = np.array([d.groups[s] for s in d.stems])
    frag = dict(scene_baselines=[(a,100*base_p.evaluate(u-a).mean()) for a in [scene_index==s for s in scene_ids]])
    recs = {"W0":ref_s}
    boot = {"W0":bs}
    for tag in ("W0-med", "W1"):
        f = R20/f"results/D1_{tag}.npz"
        z = np.load(f)
        pred = d.predictions(z["coords"])
        recs[tag],boot[tag] = scores(d,pred)
        assert np.max(abs(np.asarray(recs[tag]["ap"])-r20_frozen[tag]["ap"])) < 1e-9
        assert np.max(abs(boot[tag]-z["draws"])) < 1e-9
        recs[tag]["diagnostics"] = diagnostics(d,groups,pred,frag,jack=False)
    for arm in (*MOS, "SxW", *[f"{k}_eq" for k in MOS]):
        chosen = choices["A0" if arm=="SxW" else arm] if not arm.endswith("_eq") else eq[arm[:-3]]
        pred = geometry(d,groups,actions,chosen,raw if arm=="SxW" else None)
        recs[arm],boot[arm] = scores(d,pred)
        recs[arm]["diagnostics"] = diagnostics(d,groups,pred,frag,jack=arm in MOS)
        if arm in MOS:
            dd = recs[arm]["diagnostics"]["jackknife_delta_pp"]
            worst = int(np.argmin(dd))
            recs[arm]["diagnostics"]["worst_delete_one_scene"] = dict(scene=scene_ids[worst],delta_mAP_pp=dd[worst])
        print("SCORE",arm,recs[arm]["ap"][0],time.process_time()-p0,flush=True)
    versus0 = {k:contrast(v,ref_s,boot[k],bs) for k,v in recs.items() if k!="W0"}
    mechanism = {k:contrast(recs["A0"],recs[k],boot["A0"],boot[k]) for k in ("W1","TP","X0","SxW")}
    v=versus0["A0"]["delta_pp"]
    lo,hi=versus0["A0"]["ci95_pp"][0]
    gate=dict(gain=v[0]>=.10,ci_lower=lo>0,strict=v[-1]+v[-2]>0,ap50=v[1]>=-.10,
              wins_W1=mechanism["W1"]["delta_pp"][0]>0,wins_TP=mechanism["TP"]["delta_pp"][0]>0,
              wins_X0=mechanism["X0"]["delta_pp"][0]>0)
    passed = all(gate.values())
    support = all(l["support_ok"] for l in labels)
    if not support:
        verdict = "support_insufficient"
    elif passed:
        verdict = "B_development_pass_wait_separate_confirmation"
    elif hi < 0:
        verdict = "negative"
    elif hi < .10:
        verdict = "effect_below_relevance"
    elif lo <= 0:
        verdict = "inconclusive_or_underpowered"
    else:
        verdict = "fails_point_or_secondary_gate"
    assets=dict(domain=d.info, w1_archive_sha=sha(R20/"results/D1_W1.npz"),
                source_sha=sha(Path(__file__)),protocol=os.environ.get("R21_PROTOCOL"), literature=os.environ.get("R21_LITERATURE"))
    write(OUT/"result.json",dict(verdict=verdict,gate=gate, threshold_order=[f"{t:.2f}" for t in T],
                                reach=reach, menu=menu|{"action_count":len(actions), "modifiable_clusters":len(seen_menus),
                                     "image_classes":len(ids), "change_kinds":dict(classification)},
                                train_folds=labels, assets=assets, arms=recs, vs_W0=versus0,
                                A0_vs=mechanism, scene_ids=scene_ids, cpu_seconds=time.process_time()-p0,
                                wall_seconds=time.monotonic()-w0, maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print("DONE",verdict,gate,flush=True)

if __name__ == "__main__":
    run()
