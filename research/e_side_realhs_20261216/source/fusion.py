"""E-SIDE: fixed 26-stream WBF; replace only second native candidate bank."""
import os
import resource
import sys
import time
from pathlib import Path
from zipfile import ZipFile
from collections import Counter


import joblib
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
from e05_competition_eval import valid_box
from postproc_eval import CUTOFF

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
    saved={}
    counts=Counter()
    for i,s in enumerate(stems,1):
        nat=P._S['native']
        per=[*swapped[s],*[nms(nat[k][s],.7) for k in case['additions']],*[streams[k][s] for k,w in adds]]
        assert len(per)==26
        # Same filter, stable sort and cap as make_pool. Cache this in RAM so neither arm recomputes WBF.
        fused=P.fuse_tau(per,ww,job['tau'])
        f200=sorted((x for x in fused if valid_box(x) and x.confidence>CUTOFF),key=lambda x:-x.confidence)[:200]
        c4native=nms(c4[s],.9)
        rows,kinds=make_pool(f200,c4native,nms(nat['Best'][s],.7),46.5,4)
        orig=rerank_pool(rows,swapped[s][16],swapped[s][17],kinds,model,case['method'])
        assert orig==archive[s], "Original S0 row/score/order mismatch"
        oldtypes={(x.category,x.xywh):k for x,k in zip(rows,kinds)}
        counts['old_best_merged']+=int((kinds==2).sum())
        counts['old_best_s0_selected']+=sum(oldtypes[x.category,x.xywh]==2 for x in orig)
        counts['wbf_pre200_rows_shared']+=len(f200)
        saved[s]=f200,c4native
        if i%250==0: print("anchor original full WBF and S0 matched",i,flush=True)
    # Do not load any treatment rows before the full 1,000-image anchor matches.
    source=full/"ECDetFull"
    rep=read(checked(source/"report.json",p["ecdet_export_report_sha"]))
    assert rep["split"]=="Test1000" and rep["images"]==1000 and rep["exit_code"]==0
    assert rep["checkpoint_sha256"]==p["ecdet_checkpoint_sha"] and rep["candidate_sha256"]==p["ecdet_native_sha"]
    assert rep["labels_read"] is False and rep["ema_used"] is True and rep["ema_updates"]==50000 and rep["last_epoch"]==49
    assert rep["identity_sha256"]==p["stem_identity_sha"] and rep["row_format"]==p["row_format"]
    assert rep["identity_sha256"]==left_report["identity_sha256"] and rep["candidate_contract"]==p["candidate_contract"]
    ecd=load_bank(source,p["ecdet_native_sha"],stems)
    assert sum(map(len,ecd.values()))==rep["rows_total"]==299944
    bank={}
    for i,s in enumerate(stems,1):
        f200,c4native=saved.pop(s)
        donor=nms(ecd.pop(s),.7)
        counts['new_ecdet_valid_before_merge']+=sum(valid_box(x) and x.confidence>CUTOFF for x in donor)
        rows,kinds=make_pool(f200,c4native,donor,46.5,4)
        bank[s]=rerank_pool(rows,swapped[s][16],swapped[s][17],kinds,model,case['method'])
        kinds_by_key={(x.category,x.xywh):k for x,k in zip(rows,kinds)}
        counts['new_ecdet_merged']+=int((kinds==2).sum())
        counts['new_ecdet_s0_selected']+=sum(kinds_by_key[x.category,x.xywh]==2 for x in bank[s])
        counts['changed_images']+=int(bank[s]!=archive[s])
        before=Counter((x.category,x.xywh) for x in archive[s])
        after=Counter((x.category,x.xywh) for x in bank[s])
        counts['s0_same_geometry_rows']+=sum((before&after).values())
        if i%250==0: print("E-SIDE native swap through RealCredit/NMS90/Top100",i,flush=True)
    assert len(bank)==1000 and set(bank)==set(stems) and all(len(r)<=100 for r in bank.values())
    cache=out/'e_side_s0.json.gz'
    write_predictions(cache,bank)
    atomic(out/'fusion.json',dict(exit_code=0,original_s0_exact_images=1000,
           same_wbf_pre200_and_c4_bypass=True,source_count=len(ww),pool_weight=46.5,source_weights=ww,
           anchor_receipt_sha256=sha(out/'anchor.json'),design_sha=p['design_sha'],
           donor_candidate_sha256=p['ecdet_native_sha'],donor_checkpoint_sha256=p['ecdet_checkpoint_sha'],
           donor_report_sha256=p['ecdet_export_report_sha'],native_bypass_coefficients=[4/46.5,4/46.5],
           original_native="Best79",treatment_native="ECDetFull",donor_class_nms=.7,donor_pre_top100=False,
           head=head,counts={k:int(v) for k,v in counts.items()},images=len(bank),boxes=sum(map(len,bank.values())),
           prediction_sha256=P.sha(cache),elapsed_seconds=time.monotonic()-start,
           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))

def load_bank_s0():
    path=root/LEFT['s0']
    if sha(path)!=OLD_S0: raise ValueError("Anchor S0 identity")
    return unpack(read(path))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python verification assertions must be enabled')
    with threadpool_limits(limits=1):
        main()
