"""R29-O: R28 fixed proposals, E05 reachable envelopes then conditional transfer of exposure."""
import gc
import os
import time
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
from threadpoolctl import threadpool_limits, threadpool_info

HERE = Path(__file__).resolve().parent
RUN = Path.cwd() / "runs/research"
PREV = RUN / "r28-k-local-response-20261216"
sys.path[:0] = [str(PREV), str(Path.cwd())]
import r28 as T

P = T.P
R = P.R
P.HERE = T.HERE = HERE  # inherited emit() writes only to this new run
emit, log, summary = P.emit, P.logged, P.paired_summary
PROTOCOL = "79d890370d1eb115c15e36184060527b913bce56"
B1 = RUN / "r25-a-b1-20261215" / "B1_oof.npz"
FDR = RUN / "r25-b-mh-20261215"
SHA = {
    PREV/"r28.py": "8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3",
    PREV/"lib/r27.py": "4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098",
    PREV/"local_table.npz": "a389c9bc8246b816f44646461fc390e23b154f23bad49b73f0b6405f62ba1e65",
    PREV/"oof.npz": "31cbcc8f02f7b24f0e86f25342d2ed6f21b433d944d45565df2b56f0d1397650",
    PREV/"actions.npz": "e4e79b3fe8a0e72eb0e51b58d8508ad10f0cd678bedf8f34fd7707e73e662b71",
    PREV/"matches.npz": "9e5b39ff2bd3b1840f92f4ebc85efd3b063d8ef823149cbf235f57975a2a8861",
    B1: "46d8f1f67705a364913e754efadc761948c7f705b4730233f61705e39068ad64",
}
UPPERS = ("SW", "C", "OPEN", "EIGHT")
CONFIG = dict(max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1,
              learning_rate=.08, early_stopping=False, random_state=31)


def inherited():
    for p, h in SHA.items():
        assert R.sha(p) == h, str(p)
    d, streams = P.trace()
    b, scale, initial, _, f, area = P.features(d, streams)
    del streams
    gc.collect()
    gt, cls, ix = T.gt_index(d)
    coord, valid = T.actions(b[initial], scale[initial])
    ids = initial[valid]
    n = len(ids)
    r = np.arange(n)
    moveboxes = coord[valid].reshape(n, 8, 4)
    assert n == 13071 and d.m[ids].sum() == 3045
    assert (np.diff(ids)>0).all()
    with np.load(PREV/"local_table.npz") as a:
        assert list(a["stems"]) == d.stems and list(a["action"]) == list(T.ACTION)
        assert list(a["axis"]) == ["x", "y"]
        assert np.array_equal(a["row"], ids) and np.array_equal(a["fold"], d.fo[ids])
        assert np.array_equal(a["candidate"], coord[valid]) and np.array_equal(a["W0"], b[ids])
        z = a["delta_tp_across_t"].reshape(n, 8)
        hits = a["baseline_tp"]
    with np.load(PREV/"oof.npz") as a:
        assert np.array_equal(a["row"], ids) and np.array_equal(a["fold"], d.fo[ids])
        _, axis, c, t, s, modes = T.decide(ids, a["joint"], a["geometry_k"], a["perm_k"])
        for k, arr in dict(axis=axis, move=c, T_sign_mode=t, S_sign_mode=s, **modes).items():
            assert np.array_equal(arr, a[k])
    pi = 4*axis + modes["JOINT"]
    add = 4*axis + modes["ADD"]
    assert c.sum() == 5676 and (c & (pi!=add)).sum() == 1103
    proposal = moveboxes[r, pi]
    with np.load(PREV/"actions.npz") as a:
        assert np.array_equal(a["row"], ids[c]) and np.array_equal(a["W0"], b[ids[c]])
        for k, mode in modes.items():
            assert np.array_equal(a[k], moveboxes[r, 4*axis+mode][c])
    delta = (proposal - b[ids])/scale[ids]
    assert abs(np.abs(delta).sum(1) - .025).max()<1e-10
    assert abs((delta*delta).sum(1) - 2/80**2).max()<1e-10
    base = {}
    with np.load(PREV/"matches.npz") as a:
        for k, key, old, index in (("W0", "W0", 43.301305651336754, None),
                                   ("C", "JOINT", 43.31004814798545, pi),
                                   ("ADD", "ADD", 43.31074683791703, add)):
            x = b.copy()
            if index is not None:
                x[ids[c]] = moveboxes[r, index][c]
            temp = P.score(d, x, gt, ix)
            assert np.array_equal(temp[1], a[key]) and abs(temp[3]["mAP12"]["point"]-old)<1e-8
            base[k] = temp
        assert abs(base["W0"][0].mean(0)-d.ref_ap[:606,1:]).max()<1e-8
    with np.load(B1) as a:
        assert list(a["stems"]) == d.stems and np.array_equal(a["fold"], d.fo)
        assert list(a["arms"])[1] == "split-h" and np.array_equal(a["scores"][:,0], d.s)
        credit = a["scores"][ids,1]
        assert np.isfinite(credit).all()
    # B700 FP32 query attached by the audited native identity, not by BF16 rank.
    with np.load(FDR/"fdr_actions.npz") as a:
        j = np.searchsorted(a["linked"], ids)
        assert np.array_equal(a["linked"][j], ids)
        native_id = a["queries"][j]
        assert np.array_equal(native_id//300, d.im[ids])
    with np.load(FDR/"fdr.npz") as a:
        native = a["hidden"].reshape(-1,256)[native_id]
        logits = a["logits"].reshape(-1,12)[native_id]
    f = {k:v[valid] for k,v in f.items()}
    assert native.dtype == f["H"].dtype == logits.dtype == np.float32
    x = np.column_stack([f[k] for k in "GHLP"]+[logits])
    diff = native - f["H"]
    assert x.shape == (n,478) and np.isfinite(x).all() and np.isfinite(diff).all()
    scene = np.array([d.groups[d.rows[i].stem] for i in ids])
    result = dict(stems=d.stems, row=ids, fold=d.fo[ids], native_id=native_id,
                  pi=pi, add=add, c=c, scene=scene, axis=axis, t=4*axis+t, s=4*axis+s,
                  gk=4*axis+modes["G-K"], hit=hits, z=z, proposal=proposal, credit=credit)
    emit("identity.json", dict(protocol=PROTOCOL, inherited={str(k):v for k,v in SHA.items()},
         full_rows=len(b), legal=n, columns_x=x.shape[1], distinct_queries=len(np.unique(native_id)),
         historical_mAP12={k:v[3]["mAP12"]["point"] for k,v in base.items()},
         historical_all_gt_threshold_matches_exact=True, original_oof_actions_exact=True,
         libraries=threadpool_info(), python=sys.version, sklearn=sklearn.__version__,
         imported_sources={m.__name__:dict(path=m.__file__,sha256=R.sha(Path(m.__file__)))
                           for m in [T,P,R,P.A,P.C,sys.modules["e05_competition_eval"]]}))
    return d,b,gt,cls,ix,moveboxes,base,result,x,diff,area[valid]


def advance(states, choices):
    """Preserve the antichain of inclusion-maximal GT consumption sets, not just cardinality."""
    if not choices or choices == {()}:
        return states
    candidates = set()
    for used in states:
        for order in choices:
            for bit in order:
                if not used & bit:
                    candidates.add(used|bit)
                    break
            else:
                candidates.add(used)
    if len(candidates) == 1:
        return tuple(candidates)
    out = []
    for s in sorted(candidates, key=int.bit_count, reverse=True):
        if all(s & t != s for t in out):
            out.append(s)
            if len(out)>4096:
                raise MemoryError("protocol antichain limit")
    return tuple(out)


def ap_virtual(d, flags):
    ap = np.empty((12,606,10))
    cnt = np.array([np.bincount([v.category for v in d.gt[s]],minlength=12) for s in d.stems])
    w = d.W[:606]
    for cat, rows in enumerate(d.orders):
        mask = flags[rows].T
        ap[cat] = R.paired(w, w@cnt[:,cat], d.im[rows], np.nonzero(mask)[1],
                           np.r_[0,mask.sum(1).cumsum()])
    return ap


def envelope(d, gt, ix, moveboxes, base, hist):
    ids, pi, add, c = (hist[k] for k in ("row","pi","add","c"))
    # Zero is W0, 1..8 are the eight R28 actions.
    slot = np.full(len(d.rows),-1,int)
    slot[ids] = np.arange(len(ids))
    virtual = np.zeros((4,len(d.rows),10),bool)
    # signed per-action, per-threshold decision, before any other edits
    local = np.zeros((len(ids),8,10),np.int8)
    changes = np.zeros((len(ids),10),np.int16)
    hits = np.zeros((len(ids),10),bool)
    count, span = np.zeros(len(ids),int), 0.
    peak = np.zeros(4,int)
    multi = np.zeros(4,int)
    for im,stem in enumerate(d.stems):
        ii = np.arange(100*im, 100*im+100)
        for cat, gi in ix[stem].items():
            rows = ii[d.cls[ii]==cat]
            if not len(rows):
                continue
            assert (np.diff(d.rank[rows])>0).all()
            truth = gt[gi]
            order, options = [], []
            for i in rows:
                r = slot[i]
                ref = d.rows[i].ref
                if r<0:
                    acts = (ref.xyxy,)
                    menu = ((0,),)*4
                else:
                    acts = (ref.xyxy, *(P.C.box_at(ref, bb).xyxy for bb in moveboxes[r]))
                    u,v = int(pi[r])+1, int(add[r])+1
                    menu = ((v,u) if c[r] else (0,), (0,u) if c[r] else (0,),
                            (0,u), tuple(range(9)))
                table = tuple(P.A.ovs(box, truth) for box in acts)
                order.append(table)
                options.append(menu)
                if r>=0:
                    mat = np.asarray([[a for j,a in sorted(line)] for line in table])
                    mn,mx = mat.min(0),mat.max(0)
                    span = max(span,float(np.max(mx-mn)))
                    pivot = (mn[:,None]<R.T) & (mx[:,None]>=R.T)
                    assert span < .05 and pivot.sum(1).max()<=1
                    count[r] = pivot.sum()
            for h,thr in enumerate(R.T):
                states = [(0,)]*4
                sizes = [0]*4
                prefix = 0
                for i,table,menu in zip(rows,order,options):
                    r = slot[i]
                    # Convert local gt id to a Python (unbounded) bit mask.
                    active = [tuple(1<<int(j) for j,u in act if u>=thr) for act in table]
                    if not any(active):
                        continue
                    now = [next((bit for bit in line if not prefix & bit),0) for line in active]
                    if r>=0:
                        hits[r,h] = now[0]!=0
                        local[r,:,h] = np.array([int(bit!=0)-int(now[0]!=0) for bit in now[1:]])
                        changes[r,h] = sum(bool((1<<int(j)) & ~prefix) for j in range(len(gi))
                                            if len({(1<<int(j)) in q for q in active})>1)
                    prefix |= now[0]
                    for k,op in enumerate(menu):
                        states[k] = advance(states[k], {active[j] for j in op})
                        peak[k] = max(peak[k],len(states[k]))
                        multi[k] += int(len(states[k])>1)
                        new = max(q.bit_count() for q in states[k])
                        assert new-sizes[k] in (0,1)
                        virtual[k,i,h] = new>sizes[k]
                        sizes[k] = new
    assert np.array_equal(local.sum(2),hist["z"]) and np.array_equal(hits,hist["hit"])
    assert np.array_equal(hits[:,0],d.m[ids])
    mixed = (hist["z"].max(1)>0)&(hist["z"].min(1)<0)
    ncrit = changes.sum(1)
    assert (ncrit<=count).all() and (ncrit[mixed]>=2).all()
    assert (np.abs(hist["z"][ncrit<=1])<=1).all()
    val = {}
    aps = {}
    for k, arm in enumerate(UPPERS):
        ap = ap_virtual(d,virtual[k])
        aps[arm] = ap
        ref = "ADD" if arm=="SW" else "W0"
        for old in (ref,"C"):
            assert (ap>=base[old][0]-1e-8).all(), (old,arm)
        if arm=="OPEN":
            assert (ap>=aps["C"]-1e-8).all()
        if arm=="EIGHT":
            assert all((ap>=aps[t]-1e-8).all() for t in ("OPEN","SW"))
        delta = ap - base[ref][0]
        val[arm] = dict(against=ref, mAP12=summary(ap.mean((0,2))), AP=summary(ap.mean(0)),
                        lift=summary(delta.mean((0,2))), lift_AP=summary(delta.mean(0)),
                        lift_per_class=delta[:,0].mean(1), max_antichain=peak[k],
                        nontrivial_prefixes=multi[k])
    np.savez(HERE/"bounds.npz", virtual_tp=virtual, arms=UPPERS, action_changes=local,
             row=ids, pivotal_available=changes, pivotal_total=count)
    return dict(upper=val, max_single_GT_range=span, at_most_one_threshold=True,
                raw_pivot_histogram=np.bincount(count), available_pivot_histogram=np.bincount(ncrit),
                mixed_sign=mixed.sum(),mixed_single_pivot=(mixed&(ncrit<=1)).sum(),
                net_zero_with_bit_change=((local!=0).any((1,2)) & (hist["z"]==0).all(1)).sum(),
                full_local_table_exact=True)


def exposures(d,h):
    n = len(h["row"])
    r = np.arange(n)
    z = h["z"]
    c,axis,pi,add,gk,scene = [h[k] for k in ("c","axis","pi","add","gk","scene")]
    chosen = z[r,pi]
    matched = d.m[h["row"]]
    ta = z[r,h["t"]]
    sa = z[r,h["s"]]
    pivot = ta!=sa
    hist = {}
    for tag,dom in (("all",np.ones(n,bool)),("matched",matched),("unmatched",~matched)):
        def count(sel):
            key = sel & dom
            return dict(rows=key.sum(), scenes=len(np.unique(scene[key])))
        def exposure(keep):
            mask = dom & keep
            return dict(total=count(mask), gains=count(mask&(chosen>0)), losses=count(mask&(chosen<0)),
                        decisive_modes=count(mask & pivot), chosen_net=int(chosen[mask].sum()))
        any_pos = z.max(1)>0
        any_neg = z.min(1)<0
        arr = z.reshape(n,2,4)[r,axis]
        hist[tag] = dict(
            full=exposure(dom), original=exposure(c), inactive=exposure(~c),
            any=count(any_pos|any_neg), positive_only=count(any_pos&~any_neg),
            negative_only=count(any_neg&~any_pos), both=count(any_neg&any_pos),
            axis_any=count((arr!=0).any(1)), selected_sign_any=count((ta!=0)|(sa!=0)),
            axis_different=count(arr.min(1)!=arr.max(1)),
            switches={k:exposure(c&(mode!=pi)) for k,mode in (("ADD",add),("G-K",gk))})
    return hist, chosen


def learn(h, x, diff, area, d, sensitive, target):
    row = h["row"]
    n = len(row)
    ans = {k:np.full(n,np.nan) for k in ("pX","qX","pPAIR","qPAIR","pPERM","qPERM","DIRECT")}
    receipt = []
    for fold in range(5):
        tr,te = (np.flatnonzero(v) for v in (h["fold"]!=fold, h["fold"]==fold))
        assert not set(h["scene"][tr]) & set(h["scene"][te])
        O = sensitive[tr]
        assert O.any() and (~O).any()
        donor, single, same = P.per_donor(d,row,tr,area,fold)
        assert np.array_equal(np.sort(donor), np.arange(len(tr)))
        cost = {}
        def fit(label,model,X,Y,test):
            t = time.process_time()
            model.fit(X,Y)
            assert model.n_iter_ == model.max_iter
            if isinstance(model,HGC):
                assert list(model.classes_) == [0,1]
                val = model.predict_proba(test)[:,1]
            else:
                val = model.predict(test)
            ans[label][te] = val
            cost[label] = dict(core_seconds=time.process_time()-t, trees=model.n_iter_,
                               rows=len(Y), columns=X.shape[1])
        for name in ("X","PAIR","PERM"):
            train = x[tr] if name == "X" else np.column_stack([x[tr],diff[tr[donor] if name=="PERM" else tr]])
            test = x[te] if name == "X" else np.column_stack([x[te],diff[te]])
            fit("p"+name,HGC(loss="log_loss", max_iter=40, **CONFIG),train,O.astype(int),test)
            fit("q"+name,HGR(loss="squared_error",max_iter=40,**CONFIG),train[O],target[tr][O],test)
            if name=="PAIR":
                fit("DIRECT",HGR(loss="squared_error",max_iter=80,**CONFIG),train,target[tr],test)
        receipt.append(dict(fold=fold,train=len(tr),held=len(te),exposed=O.sum(),same_scene=same,
                            singleton=single,fit=cost))
        log("B solved held fold "+str(fold))
        emit("fit.json",dict(config=CONFIG,receipt=receipt))
    assert len(ans)*len(receipt)==35 and all(np.isfinite(v).all() for v in ans.values())
    return ans


def allocate(h,d,probs):
    # Never apply the old B1 score to output scores. No ranking across folds or actions.
    row = h["row"]
    idx = 8*h["fold"] + h["pi"]
    old = h["c"]
    quotas = np.bincount(idx[old],minlength=40)
    values = dict(SCORE=d.s[row], CREDIT=h["credit"], P=probs["pPAIR"], Q=probs["qPAIR"],
                  X=probs["pX"]*probs["qX"], PERM=probs["pPERM"]*probs["qPERM"],
                  DIRECT=probs["DIRECT"], PAIR=probs["pPAIR"]*probs["qPAIR"])
    keep = dict(W0=np.zeros_like(old),C=old)
    for name, priority in values.items():
        chosen = np.zeros_like(old)
        for cell, k in enumerate(quotas):
            pool = np.flatnonzero(idx==cell)
            order = np.lexsort((row[pool],-priority[pool]))
            chosen[pool[order[:k]]] = True
        assert (np.bincount(idx[chosen],minlength=40)==quotas).all()
        keep[name] = chosen
    return keep, quotas, values


def lower(dic):
    return bool(dic["valid"]>=570 and dic["ci95"][0]>0)


def effects(h, d, keep, predicted, priorities, O, target, zpi):
    im = d.im[h["row"]]
    scene = h["scene"]
    w = d.W[:606]
    def avg(x,mask=None):
        if mask is not None:
            return P.avg_by_im(w,im[mask],x[mask])
        return P.avg_by_im(w,im,x)
    def losses(pred, truth, mask=None):
        e = {k:avg((v-truth)**2,mask) for k,v in pred.items()}
        return dict(loss={k:summary(v) for k,v in e.items()},
                    improvements={k:summary(v-e["PAIR"]) for k,v in e.items() if k!="PAIR"})
    p = {k:predicted["p"+k] for k in ("X","PAIR","PERM")}
    q = {k:predicted["q"+k] for k in ("X","PAIR","PERM")}
    combined = {k:priorities[k] for k in ("X","PAIR","PERM","DIRECT")}
    zero = np.zeros(len(im))
    scores = dict(Brier=losses(p,O), conditional_MSE=losses(dict(q,ZERO=zero),target,O),
                  MSE=losses(dict(combined,ZERO=zero),target))
    book = {}
    act = keep["PAIR"]
    for name,v in keep.items():
        change = act!=v
        active = change & (zpi!=0)
        diff = (act.astype(int)-v)*zpi/10.
        book[name] = dict(chosen=v.sum(), sensitivity_hits=(O&v).sum(), sensitive_total=O.sum(),
                 original_matched=(d.m[h["row"]]&v).sum(), changed=change.sum(),
                 sensitive_precision=summary(avg(O,v)) if v.any() else None,
                 sensitive_recall=summary(avg(v,O)), positive=(v&(zpi>0)).sum(),
                 negative=(v&(zpi<0)).sum(), net=zpi[v].sum(), net_per_V=summary(avg(v*zpi/10.)),
                 changed_effective=active.sum(), effective_scenes=len(np.unique(scene[active])),
                 pair_minus_this=summary(avg(diff)))
    scores["P_minus_coverage"] = {
        k:dict(recall=summary(avg(keep["P"].astype(int)-keep[k],O)),
               precision=summary(avg(O,keep["P"])-avg(O,keep[k])))
        for k in ("SCORE","CREDIT")}
    return scores,book


def risk(a, arm, gtcls, base, prev):
    ap,mp,env,_ = a
    bap,bmp,benv,_ = base
    before,after = bmp>=0,mp>=0
    arrivals = ~before & after
    losses = before & ~after
    strict = P.TIDX
    def strat(rows):
        return P.group_risk(*[x[rows][:,strict] for x in (arrivals,losses,before,~before)])
    diff = 100*(env-benv)
    plus = np.maximum(diff,0).mean((0,2))
    minus = np.minimum(diff,0).mean((0,2))
    assert abs((ap-bap)[:,0,:].mean(0)-plus-minus).max()<1e-8
    return dict(rescue=arrivals.sum(0),damage=losses.sum(0),
                reassigned_gt=((mp!=bmp)&before&after).sum(0), strict=strat(slice(None)),
                per_class={k:strat(gtcls==i) for i,k in enumerate(R.CLASSES)},
                plus_pp=plus, minus_pp=minus,
                local_net=prev[arm]["net"],formal_net=after.sum()-before.sum())


def formal(d,b,gt,gtcls,ix,h,base,keep,skill,book):
    ids = h["row"]
    seen = {"W0":base["W0"],"C":base["C"]}
    risks = {}
    for label,act in keep.items():
        if label not in seen:
            assert act.sum()==5676
            boxes = b.copy()
            boxes[ids[act]] = h["proposal"][act]
            seen[label] = P.budgets_progress(label,boxes,gt,ix,d)
        risks[label] = risk(seen[label],label,gtcls,seen["W0"],book)
        emit("partial.json",{k:a[3] for k,a in seen.items()})
    np.savez(HERE/"matches.npz",**{k:a[1] for k,a in seen.items()})
    np.savez(HERE/"AP.npz",arms=list(seen),AP=np.stack([a[0] for a in seen.values()]),
             envelope=np.stack([a[2] for a in seen.values()]))
    delta = {k:summary((seen["PAIR"][0]-a[0]).mean((0,2))) for k,a in seen.items() if k!="PAIR"}
    change = (seen["PAIR"][0]-seen["W0"][0]).mean(0)
    w0 = delta["W0"]
    checks = dict(
        q_increment=all(lower(v) for v in skill["conditional_MSE"]["improvements"].values()),
        effective_scenes=all(book[k]["effective_scenes"]>=30 for k in ("C","X")),
        actual_local=all(lower(book[k]["pair_minus_this"]) for k in ("C","X")),
        mAP_floor=w0["point"]>=.10, mAP_interval=lower(w0),
        folds_positive=(w0["fold"]>0).sum()>=4, beats_W1=seen["PAIR"][0][:,0,:].mean()>43.42282168,
        all_controls=all(lower(v) for k,v in delta.items() if k!="W0"),
        strict_AP=(change[0,[0,9]]>=-.1).all() and change[0,8:].sum()>=0,
        strict_damage=(risks["PAIR"]["strict"]["damage_rate"][1:]<=.05).all())
    return dict(passed=all(checks.values()),gate=checks, scores={k:a[3] for k,a in seen.items()},
                pair_minus_mAP=delta, pair_minus_W0_AP=summary(change), risks=risks)


def main():
    assert not (HERE/"result.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert os.sched_getaffinity(0)=={6} and os.getpriority(os.PRIO_PROCESS,0)==19
    assert sys.version_info >= (3,10)
    with threadpool_limits(limits=1):
        assert all(v["num_threads"]==1 for v in threadpool_info())
        log("A identity and old predictions")
        d,b,gt,cls,ix,moveboxes,base,h,x,diff,area = inherited()
        log("A reachable sets and AP envelopes")
        audit = envelope(d,gt,ix,moveboxes,base,h)
        funnel,zpi = exposures(d,h)
        audit["funnel"]=funnel
        counts = funnel["all"]["full"]
        gate = dict(OPEN_point=audit["upper"]["OPEN"]["lift"]["point"]>=.10,
                    gains=counts["gains"]["rows"]>=50 and counts["gains"]["scenes"]>=30,
                    losses=counts["losses"]["rows"]>=50 and counts["losses"]["scenes"]>=30)
        audit.update(gate=gate,passed=all(gate.values()))
        emit("A.json",audit)
        O = (h["z"]!=0).any(1)
        target = h["z"].sum(1)/80.
        np.savez(HERE/"opportunity.npz",**h,O=O,S=target,zpi=zpi)
        result = dict(protocol=PROTOCOL, support=gate, fits=0, verdict="STOP_A")
        if audit["passed"]:
            log("A passed; B locked fits")
            pred = learn(h,x,diff,area,d,O,target)
            keep,quota,prior = allocate(h,d,pred)
            np.savez(HERE/"oof.npz",row=h["row"],fold=h["fold"],**pred)
            np.savez(HERE/"decisions.npz",row=h["row"], quota=quota.reshape(5,8),**keep)
            skill,book = effects(h,d,keep,pred,prior,O,target,zpi)
            emit("mechanism.json",dict(skill=skill,book=book,quota=quota.reshape(5,8)))
            res = formal(d,b,gt,cls,ix,h,base,keep,skill,book)
            result.update(res, fits=35, verdict="REVIEW_INDEPENDENT_CONFIRMATION_ONLY" if res["passed"] else "STOP_B")
        result["process_seconds_before_write"] = time.process_time()
        emit("result.json",result)
        log(result["verdict"])


if __name__=="__main__":
    main()
