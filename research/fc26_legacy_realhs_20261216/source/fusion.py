"""FC26-Legacy: cap coordinate mass only inside actual, unchanged production WBF clusters."""
import os
from importlib.metadata import version
import resource
import sys
import time
from pathlib import Path
from zipfile import ZipFile
from collections import Counter


import joblib
import numpy as np
from threadpoolctl import threadpool_limits

root = Path.cwd()
sys.path.insert(0, str(root))
from research.r45_production import produce as P  # Linux normalization for the sealed Windows-era inputs
from research.r44_production.common import cases, RECIPE
from r38_round8_production_contracts import checked, read, save
from r38_r39_evaluate import unpack
from r9_cpu.d2_rt_duplicates_lib import nms
from r32_production import text
from r24_data import write_predictions
from e05_competition_eval import Box, valid_box
from research.round8.box_api import trace, pretop

here = Path(__file__).resolve().parent
plan_file = here / 'anchor-plan.json'
p=read(here/'frozen-plan.json')
plan = read(plan_file)
past = root / plan['historical_directory']
full = root / plan['full_directory']
out = here.parent
from sealed import LEFT, SLOT, sha, input_record, OLD_S0, atomic
from research.r44_production.fusion import make_pool, rerank_pool
case = cases(read(RECIPE))['V38']


def load_bank(folder, sha, stems):
    rows = unpack(read(checked(folder / 'candidates.json.gz', sha)))
    assert set(rows) == set(stems) and len(rows) == 1000, folder
    return rows


def stream(raw, stems):
    return {s: nms([b for b in raw[s] if b.confidence >= .001], .7) for s in stems}


def main():
    start = time.monotonic()
    assert read(out/'anchor.json')['anchor_exact'] is True
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert Path(sys.executable).parent == root/'runs/ops/r45-production-20261207/prodenv/bin'
    for pkg,want in p['prodenv_versions'].items():
        assert version(pkg)==want,(pkg,version(pkg),want)
    for rel,want in p['source_pins'].items():
        checked(root/rel,want)
    checked(past / 'run/frozen-plan.json', plan['historical_plan_sha256'])
    registry = read(checked(past / 'run/registry.json', plan['historical_registry_sha256']))
    prior = registry['P13+ECDet2']
    head = prior['head']
    model = joblib.load(checked(root / head['path'], head['sha256']))
    assert case['method'] == 'TransferExpanded' and model.n_features_in_ == 32 and case['c4_nms'] == .7 and head['sha256']==p['head_sha']
    full_rc = {}
    for name in ('C4Full','RFFull'):
        checkpoint_digest=plan['full_ema_checkpoint_sha256'][name]
        report = full / name / 'report.json'
        rep = read(report)
        assert rep['split'] == 'Test1000' and rep['images'] == 1000 and rep['exit_code'] == 0, name
        assert rep['checkpoint_sha256'] == checkpoint_digest and rep['labels_read'] is False and rep['ema_used'] is True, name
        full_rc[name] = dict(report_sha256=P.sha(report), candidate_sha256=rep['candidate_sha256'], checkpoint_sha256=checkpoint_digest)

    stems, native, weights, base = P.load_base()
    streams, r45_rc = P.load_r45(root / 'runs/ops/r45-test1000-20261207/full-01', stems)
    assert all(r['candidate_sha256'] == prior['r45_candidates'][n]['candidate_sha256'] for n, r in r45_rc.items())
    assert list(weights) == prior['members']['base_weights']
    assert case['additions'] == prior['members']['context_additions']
    job = prior['job']
    assert job['version'] == 'V38' and not job['replace_c3'] and job['tau'] == .001
    assert job['family'] == [['ECDet',2]] and (weights[14],case['additions']['C4']) == (4,4)
    c4 = load_bank(full/'C4Full',full_rc['C4Full']['candidate_sha256'],stems)
    rf = load_bank(full/'RFFull',full_rc['RFFull']['candidate_sha256'],stems)
    swapped = {s: [*base[s][:14], nms(rf[s], .7), *base[s][15:]] for s in stems}
    P._S.update(native={**native,'C4':c4},ww=weights,prepared=swapped,r45=streams,jobs={})
    left_report=input_record(LEFT)
    left=load_bank(root/LEFT['detector'],LEFT['candidate_sha256'],stems)
    archive = load_bank_s0()
    assert set(archive)==set(stems)
    streams['IRX-real']=stream(left,stems)
    adds=job['r45']+[['IRX-real',2]]
    total=sum(weights)+sum(case['additions'].values())+sum(w for _,w in adds)
    assert total==46.5 and sum(n=='IRX-real' for n,w in adds)==1
    assert list(case['additions'])==['C3','Best','C4']
    assert [x[0] for x in adds]==['R45Final','R45Best','IRX-real']
    assert case['best_weight']==p['native_scale'][0]==4 and p['native_scale'][1]==46.5
    assert p['original_anchor_sha']==LEFT['zip_sha'] and total==p['total_wbf_weight']
    ww=[*weights,*case['additions'].values(),*[w for _,w in adds]]
    assert len(ww)==p['source_count']==26
    family=np.arange(26,dtype=np.int64)
    assert p['historical_repeated_groups']==[list(range(12)),[16,17,21],[18,20]]
    for same in p['historical_repeated_groups']:
        family[same]=same[0]
    assert tuple(family[x] for x in (19,23,24,25))==(19,23,24,25)
    saved={}
    counts=Counter()
    for i,s in enumerate(stems,1):
        nat=P._S['native']
        per=[*swapped[s],*[nms(nat[k][s],.7) for k in case['additions']],*[streams[k][s] for k,w in adds]]
        assert len(per)==26
        fused,clusters=trace(per,ww)
        assert len(fused)==len(clusters)
        if i<=8:
            assert fused==P.fuse_tau(per,ww,job['tau']),"Raw WBF trace differs from installed production WBF"
        c4native,best=nms(c4[s],.9),nms(nat['Best'][s],.7)
        rows,kinds=make_pool(fused,c4native,best,total,4)
        orig=rerank_pool(rows,swapped[s][16],swapped[s][17],kinds,model,case['method'])
        assert orig==archive[s], "Original S0 row/score/order mismatch"
        # Keep only cached box geometry and bypass provenance, not a second set
        # of clusters. No treatment scoring begins until the old S0 is sealed.
        trial=[]
        for b,c in zip(fused,clusters):
            z=cap_geometry(b,c,family)
            trial.append(z)
            counts['original_wbf_clusters']+=1
            counts['wbf_geometry_changed']+=int(z.xywh!=b.xywh)
        assert len(trial)==len(fused) and all((b.category,b.confidence)==(z.category,z.confidence) for b,z in zip(fused,trial))
        saved[s]=(pretop(trial),c4native,best)
        if i%250==0: print("Original native WBF and S0 matched",i,flush=True)
    counts['original_exact_images']=len(saved)
    assert len(saved)==len(stems)==1000
    print("Frozen full anchor now exact; applying original downstream to FC26-Legacy",flush=True)
    bank={}
    for i,s in enumerate(stems,1):
        candidate,c4native,best=saved.pop(s)
        rows,kinds=make_pool(candidate,c4native,best,total,4)
        bank[s]=rerank_pool(rows,swapped[s][16],swapped[s][17],kinds,model,case['method'])
        counts['changed_images']+=int(bank[s]!=archive[s])
        before=Counter((b.category,b.xywh) for b in archive[s])
        after=Counter((b.category,b.xywh) for b in bank[s])
        counts['s0_equal_class_coordinates']+=int(sum((before&after).values()))
        if i%250==0: print("FC26-Legacy S0",i,flush=True)
    assert set(bank)==set(stems) and all(len(r)<=100 for r in bank.values())
    assert counts['changed_images']>0 and counts['wbf_geometry_changed']>0,"Intervention not materialized"
    cache=out/'fc26_s0.json.gz'
    write_predictions(cache,bank)
    atomic(out/'fusion.json',dict(exit_code=0,original_s0_exact_images=1000,raw_trace_native_exact_images=8,
           original_cluster_members_and_prefusion_scores_preserved=True, both_native_bypasses_preserved=True,
           source_count=len(ww),pool_weight=float(total),source_weights=[float(x) for x in ww],
           anchor_receipt_sha256=sha(out/'anchor.json'),design_sha=p['design_sha'],
           family_by_slot=family.tolist(),native_bypass_coefficients=[4/46.5,4/46.5],
           head_sha256=head['sha256'],counts={k:int(v) for k,v in counts.items()},images=len(bank),boxes=sum(map(len,bank.values())),
           prediction_sha256=P.sha(cache),elapsed_seconds=time.monotonic()-start,
           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))

def cap_geometry(b,cl,family):
    """R44 max/sum cap. Return identity for exact algebraic no-op clusters."""
    if len(cl)<=1:return b
    z=np.asarray(cl)
    fid=family[z[:,3].astype(np.intp)]
    groups=np.unique(fid)
    # One family has a common scale; one row in every family has factor 1.
    # Preserve the original production box in either case, rather than use
    # unrelated float32-to-float64 drift as a coordinate intervention.
    if len(groups)==1 or len(groups)==len(fid):return b
    mass=z[:,1].copy()
    for g in groups:
        mask=fid==g
        m=mass[mask]
        mass[mask]*=m.max()/m.sum()
    x1,y1,x2,y2=(z[:,4:]*mass[:,None]).sum(0)/mass.sum()
    return Box(b.category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),b.confidence)

def load_bank_s0():
    path=root/LEFT['s0']
    if sha(path)!=OLD_S0: raise ValueError("Anchor S0 identity")
    return unpack(read(path))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python verification assertions must be enabled')
    with threadpool_limits(limits=1):
        main()
