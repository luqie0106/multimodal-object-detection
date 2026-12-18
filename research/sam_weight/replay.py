#!/usr/bin/env python3
"""Locked H600 geometry-dose replay. No images, inference, fit, or Test1000."""
from collections import Counter
from pathlib import Path
import hashlib, json, os, resource, sys, time
import numpy as np

ROOT = Path.cwd()
RUN = ROOT / "runs/research"
G1 = RUN / "sam-geometry-20261212"
HG = RUN / "kiro-hedge-hg1-20261213-01"
AGR = RUN / "kiro-sam-n/scores"
PROD = ROOT / "runs/production/irx-fixed-20261214b/source"
ALPHAS = (.33, .27, .39)
VALID_IOU = (.75, .90, .95)
NAMES = ("P13E2", "P2E2")
EXPECTED = {
    PROD / "sam_agree.py": "f888f3d3dd42dbe91978a9348842e11bc574bd16a67272bba996ee2a765852d5",
    PROD / "hs.py": "d66823f7cce0869070f6f641156bf6ec92bab99257ff34f17baa67ec71377fac",
    G1 / "src/research/sam_geometry_20261212/common.py": "b65c6510ae35315ce19969192eae726d3e08637d1984242c16ea4cb2faf5abec",
    G1 / "src/research/sam_geometry_20261212/protocol.json": "96a5a00a138846fd86580513ada52a40cf1d056fc254441576eab9a0ea13ea3e",
    HG / "research/kiro/hedge/hedge.py": "45566d8ace87b4373dd58c162b601fb467c53cce9752f62d3faf6a925cc59402",
    HG / "research/kiro/hedge/protocol.json": "a80d70130cd7cfa399927840607e2db9e7a48c54b40d3aa1ee114c8091a5d104",
    HG / "research/kiro/sam_next/rule.py": "07728110597f482daae015675b1d4b11e720c3476010dd3c877feb5a64c494da",
    HG / "research/kiro/sam_next/blend.py": "e1af3bcab87d6b4394975f1a213ce6ff82d7cc041bb43a1255e836dbe1a787a4",
    HG / "hg1-h600/report.json": "573cc0ed315d8454131630958a2556c1f2306ead55b360a01c94d2190d8445a4",
    AGR / "P13E2.json.gz": "e16f3fa662eefbf264b108533b489066d9bb891e73cc7d00bd7df3ede7f4dca8",
    AGR / "P2E2.json.gz": "0ee13586a884366ff2d7cbb1a2f3c7aac7b4e0bb2a3e767e64bb68ea1fc207e1",
}


def literal_mix(Box, original, s2, p):
    return [x if x is y else Box(x.category,
            tuple(a + p * (b-a) for a,b in zip(x.xywh,y.xywh)), x.confidence)
            for x,y in zip(original,s2)]


def turnover(ref, new, stems, scene):
    rem = ref.keys() - new.keys()
    gain = new.keys() - ref.keys()
    return dict(ref_tp=len(ref), arm_tp=len(new), gained_gt=len(gain), lost_gt=len(rem),
                gained_scenes=len({scene[s] for _,s,_ in gain}),
                lost_scenes=len({scene[s] for _,s,_ in rem}))


def evaluate_pool(name, kit, context):
    C, V, R, B, H, P, E, Box, top, thresholds = kit
    cfg, base_report, stems, dims, scene, fold, truth, weights = context
    lock = cfg["sources"][name]
    score_bank = E.unpack(P.read(AGR / (name + ".json.gz")))
    before = C.load_source(ROOT, lock, stems)
    e0 = base_report["sources"][name]["arms"]
    assert set(score_bank) == set(stems) == set(before)
    s2, alt, n33 = {}, {}, {}
    sha_cache = hashlib.sha256()
    stats = Counter()
    evs = {}
    for s in stems:
        ev = C.read_evidence(G1 / "evidence", s, {name:before}, dims[s])[name]
        sha_cache.update(bytes.fromhex(C.sha(C.evidence_path(G1/"evidence",s))))
        target, moved, delta = C.apply(before[s],ev,dims[s],"S2",cfg["strategies"]["S2"])
        s2[s], alt[s], evs[s] = target, H.sam_alt(ev), ev
        n33[s] = literal_mix(Box,before[s],target,.33)
        assert n33[s] == R.apply_rows(before[s],ev,dims[s],{"intensity":.33,"groups":"global"})[0]
        stats.update(rows=len(moved),moved_rows_at_any_nonzero_alpha=int(moved.sum()),
                     empty_masks=int((ev["area"]==0).sum()),moved_edges=int((delta!=0).sum()))
    scores, basis = B.score_maps(n33,before,score_bank,stems)
    assert basis == "REF"
    drift = 0.
    for s, ev in evs.items():
        q = C.iou_pairs(ev["prompt"],ev["sam"])
        q[ev["area"]==0]=1.
        scr = np.array([b.confidence for b in before[s]])
        match = scr-.20*np.maximum(scr-.001,0)*(1-np.clip(q,0,1))
        drift = max(drift,float(np.max(np.abs(match-scores[s]),initial=0.)))
    assert drift < 1e-9, (name,drift)
    del evs
    cfg_h = H.config()["hedge"]
    assert (cfg_h["lambda"],cfg_h["min_iou_to_primary"],cfg_h["max_iou_to_primary"]) == (.03,.5,.995)
    result = dict(pool=name, s0_sha256=lock["sha256"], evidence_sha256_ordered_digests=sha_cache.hexdigest(),
                  rows_and_gates=dict(stats), agree20_max_abs_drift=drift, arms={})
    print("ALIGNED",name,sum(map(len,before.values())),flush=True)
    idt = [thresholds.index(t) for t in VALID_IOU]
    noflags = {s:[False]*len(top(before[s])) for s in stems}

    def fold_mAP(bank):
        out = []
        for f in range(5):
            ids = [s for s in stems if fold[s] == f]
            out.append(E.metrics({s:truth[s] for s in ids},{s:bank[s] for s in ids})["mAP50-95"])
        return out

    # Native geometry on the same Agree20 score ranking; only matching diagnostics (not another AP arm).
    s0_locked = {s:top(p) for s,p in B.rescore(before,scores).items()}
    native_hit = H.accounting(truth,s0_locked,noflags,stems)
    for alpha in ALPHAS:
        geo = n33 if alpha == .33 else {s:literal_mix(Box,before[s],s2[s],alpha) for s in stems}
        assert all(len(geo[s])==len(before[s]) and all(
            b.category==a.category and b.confidence==a.confidence for a,b in zip(before[s],geo[s]))
            for s in stems)
        # HG1 alternate boxes still identify the original prompt rows: no sort
        # before the ordinal consumer. The unchanged assemble() sorts and caps.
        prim = B.rescore(geo,scores)
        prim_top = {s:top(p) for s,p in prim.items()}
        # Only this diagnostic view is sorted independently of the SAM evidence.
        primary_hits = H.accounting(truth,prim_top,noflags,stems)
        pred, flags, counts = H.build(prim,{"sam":alt},["sam"],dims,stems,.03,.5,.995)
        counts.update(rows_post_cap=sum(map(len,pred.values())),max_per_image=max(map(len,pred.values())))
        assert all(pred[s] == top(pred[s]) and
                   [b for b,f in zip(pred[s],flags[s]) if not f] == prim_top[s][:len(pred[s])-sum(flags[s])]
                   for s in stems)
        met, table, sizes = V.score_table(truth,dims,stems,pred,weights)
        hits = H.accounting(truth,pred,flags,stems)
        folds = fold_mAP(pred)
        if alpha == .33:
            expected = e0["HS"]["metrics"]
            bad = {k:(met[k],expected[k],100*(met[k]-expected[k])) for k in H.KEYS
                   if not abs(met[k]-expected[k])<1e-10}
            if met["by_iou"]!=expected["by_iou"]:
                bad["by_iou"]={t:(x,expected["by_iou"][t],100*(x-expected["by_iou"][t]))
                               for t,x in met["by_iou"].items() if x!=expected["by_iou"][t]}
            if counts!=e0["HS"]["counts"]:
                bad["counts"]=(counts,e0["HS"]["counts"])
            if bad:
                raise RuntimeError((name,".33 baseline parity",bad))
            ref_hits, ref_table, ref_folds, ref_counts, ref_primary_hits = hits,table,folds,counts,primary_hits
            print("REFERENCE_MATCHES_HG1",name,met["mAP50-95"],flush=True)
        final_risk = {f"{thresholds[i]:.2f}":turnover(ref_hits[i],hits[i],stems,scene) for i in idt}
        source_risk = {f"{thresholds[i]:.2f}":turnover(native_hit[i],primary_hits[i],stems,scene) for i in idt}
        p_risk = {f"{thresholds[i]:.2f}":turnover(ref_primary_hits[i],primary_hits[i],stems,scene) for i in idt}
        # Subset of final losses that were already matched by the native same-score parent.
        for i in idt:
            final_risk[f"{thresholds[i]:.2f}"]["lost_also_native_before_sam"] = len(
                (ref_hits[i].keys() - hits[i].keys()) & native_hit[i].keys())
        result["arms"][format(alpha,".2f")] = dict(
            metrics=met, paired_vs_33=V.paired(table,ref_table),
            fold_delta_pp=[100*(a-b) for a,b in zip(folds,ref_folds)], hs=counts,
            hs_delta_counts={k:n-ref_counts[k] for k,n in counts.items()},
            final_turnover_vs_33=final_risk, primary_turnover_vs_33=p_risk,
            primary_turnover_vs_native_same_agree20=source_risk)
        print("RESULT",name, alpha, met["mAP50-95"],flush=True)
        if alpha==.33:
            # Both baselines must pass before either new dose is opened.
            yield result
    yield result


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] in ("","-1")
    assert len(os.sched_getaffinity(0)) == 1
    assert all(os.environ[key]=="1" for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"))
    for path,sha in EXPECTED.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha, path
    sys.path[:0]=[str(HG/"research/kiro/hedge"),str(ROOT)]
    import hedge as H
    C,V,R,B = H.setup(G1/"src/research/sam_geometry_20261212")
    import r15_score as P
    import r38_r39_evaluate as E
    from e05_competition_eval import Box, top_predictions, IOU_THRESHOLDS
    P.configure_cpu_environment()
    assert len(sys.argv)==2
    dest=Path(sys.argv[1])
    assert not dest.exists()
    cfg=C.load_protocol()
    spec, stems, _, dims, scene, fold=C.h600(ROOT,cfg)
    truth=C.truth(ROOT,spec,stems)
    assert len(stems)==600 and sum(map(len,truth.values()))==4028
    old=P.read(HG/"hg1-h600/report.json")
    weights=C.scene_draws(stems,scene,600,20261207)
    ctx=(cfg,old,stems,dims,scene,fold,truth,weights)
    kit=(C,V,R,B,H,P,E,Box,top_predictions,IOU_THRESHOLDS)
    record=dict(scope="H600 locked no-Full RGB ECDet mature proxies; not RealHS-labeled and not independent test",
                frozen_coefficients=list(ALPHAS), images=len(stems), scenes=len(set(scene.values())),
                inputs={str(k.relative_to(ROOT)):v for k,v in EXPECTED.items()}, pools={})
    started=time.perf_counter()
    pools={name:evaluate_pool(name,kit,ctx) for name in NAMES}
    for name in NAMES:
        next(pools[name])
    print("BOTH_BASELINES_VERIFIED",flush=True)
    for name in NAMES:
        record["pools"][name]=next(pools[name])
    use=resource.getrusage(resource.RUSAGE_SELF)
    record["resources"]=dict(cpu_seconds=use.ru_utime+use.ru_stime,wall_seconds=time.perf_counter()-started,
                             peak_rss_kib=use.ru_maxrss,visible_cuda=os.environ["CUDA_VISIBLE_DEVICES"])
    record["result"]="PASS_REPLAY"
    C.write_json(dest,record)


if __name__=="__main__":
    main()

