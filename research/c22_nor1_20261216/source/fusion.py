"""C22-noR1: frozen 22-slot subset, exact S0 anchor, one unlabeled production candidate."""
import math
import hashlib
import struct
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

here = Path(__file__).resolve().parent
plan_file = here / 'anchor-plan.json'
c22=read(here/'frozen-plan.json')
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
    assert case['method'] == 'TransferExpanded' and model.n_features_in_ == 32 and case['c4_nms'] == .7
    full_rc = {}
    for name in ('C4Full','RFFull'):
        checkpoint_digest=plan['full_ema_checkpoint_sha256'][name]
        report = full / name / 'report.json'
        rep = read(checked(report,c22['full_inputs'][name]['report_sha256']))
        assert rep['candidate_sha256']==c22['full_inputs'][name]['candidate_sha256']
        assert rep['split'] == 'Test1000' and rep['images'] == 1000 and rep['exit_code'] == 0, name
        assert rep['checkpoint_sha256'] == checkpoint_digest and rep['labels_read'] is False and rep['ema_used'] is True, name
        full_rc[name] = dict(report_sha256=P.sha(report), candidate_sha256=rep['candidate_sha256'], checkpoint_sha256=checkpoint_digest)

    assert sha(Path(P.__file__))=="7791aa219410ca3376f980691deb0ec8fd76989f85327f5c60e846d42517002e"
    assert sha(root/"research/r44_production/fusion.py")=="9f5d9b0ba0b1bdf2b6e4c9e129459058d404b34868b79b964ef1eafbbbfa887b"
    stems, native, weights, base = P.load_base()
    import r29_astra_production as original
    assert [x['id'] for x in read(original.ASSET_FILE)['members']][:12]==c22["slot_sequence"][:12]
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
    P._S['jobs']['anchor']=(case,adds,job['tau'],model)
    # Record actual WBF output differences without another forward or a changed WBF.
    anchor_wbf=[]
    def signature(rows):
        h=hashlib.sha256()
        for r in rows:h.update(struct.pack("!i5d",r.category,*r.xywh,r.confidence))
        return len(rows),h.digest()
    core=P.fuse_tau
    def observe(per,ww,tau):
        rows=core(per,ww,tau)
        anchor_wbf.append(signature(rows))
        return rows
    P.fuse_tau=observe
    for i,s in enumerate(stems,1):
        assert P.predict((s,'anchor'))[1]==archive[s], f"Real anchor fused row mismatch: {s}"
        if i%250==0: print("fused original replay",i,flush=True)
    P.fuse_tau=core
    assert len(anchor_wbf)==1000
    assert c22["original_anchor"]==LEFT["zip_sha"]
    vector_path=here/"parent-slots.json"
    assert sha(vector_path)==c22["source_vector_sha256"]
    slots=read(vector_path)
    assert [x["slot"] for x in slots]==list(range(26))
    assert [weights[i] for i in range(20)]+list(case["additions"].values())+[x[1] for x in adds]==[x["old"] for x in slots]
    assert [x['name'] for x in slots]==c22["slot_sequence"]
    assert c22["remove_slots"]==[7,8,9,10] and c22["slot_sequence"][7:11]==["r1full_1280","r1full_1280_flip","r1full_1536","r1full_tiles_2x2"]
    keep=[j for j in range(26) if j not in c22["remove_slots"]]
    ww=[slots[j]["old"] for j in keep]
    assert len(ww)==22 and math.isclose(math.fsum(ww),46.5-4.5*7/22,rel_tol=0,abs_tol=1e-12)
    assert all(w>0 and math.isfinite(w) for w in ww)
    assert case['best_weight']==c22['native_numerator_best']==c22['native_numerator_c4']==4
    assert c22['native_denominator']==46.5
    assert list(case['additions'])==['C3','Best','C4'] and [x[0] for x in adds]==['R45Final','R45Best','IRX-real']
    bank={}
    counts=Counter()
    for i,s in enumerate(stems,1):
        n=P._S['native']
        per=[*swapped[s],*[nms(n[k][s],.7) for k in case['additions']],*[streams[k][s] for k,w in adds]]
        assert len(per)==26
        fused=P.fuse_tau([per[j] for j in keep],ww,job['tau'])
        counts["anchor_wbf_rows"]+=anchor_wbf[i-1][0]
        counts["candidate_wbf_rows"]+=len(fused)
        counts["wbf_output_changed_images"]+=int(signature(fused)!=anchor_wbf[i-1])
        rows,kinds=make_pool(fused,nms(c4[s],.9),nms(n['Best'][s],.7),46.5,4)
        bank[s]=rerank_pool(rows,swapped[s][16],swapped[s][17],kinds,model,case['method'])
        old=archive[s]
        counts['changed_images']+=int(bank[s]!=old)
        before=Counter((x.category,x.xywh) for x in old)
        after=Counter((x.category,x.xywh) for x in bank[s])
        counts['s0_same_geometry_rows']+=sum((before&after).values())
        if i%250==0: print("C22-noR1 WBF through RealCredit/NMS90/Top100",i,flush=True)
    assert len(bank)==1000 and set(bank)==set(stems) and all(len(r)<=100 for r in bank.values())
    cache=out/'c22_s0.json.gz'
    write_predictions(cache,bank)
    atomic(out/'fusion.json',dict(exit_code=0,original_s0_exact_images=1000,
           source=left_report,full_inputs=full_rc,pool_weight=math.fsum(ww),kept_slots=keep,anchor_receipt_sha256=sha(out/'anchor.json'),
           vector_commit=c22['vector_commit'],vector_sha256=c22['source_vector_sha256'],
           source_weights=ww,native_bypass_coefficients=[4/46.5,4/46.5],head=head,counts=dict(counts),
           images=len(bank),boxes=sum(map(len,bank.values())),prediction_sha256=P.sha(cache),
           elapsed_seconds=time.monotonic()-start,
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
