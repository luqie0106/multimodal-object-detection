"""Locked two-Real x2 replacement of the sole IRX slot, inherited P13-swap3 fusion."""
import os
import resource
import sys
import time
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from pair import merged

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
plan_file = here / 'frozen-plan.json'
plan = read(plan_file)
past = root / plan['historical_directory']
full = root / plan['full_directory']
out = here.parent
from sealed import LEFT, RIGHT, SLOT, sha, input_record, OLD_S0, atomic
case = cases(read(RECIPE))['V38']


def load_bank(folder, sha, stems):
    rows = unpack(read(checked(folder / 'candidates.json.gz', sha)))
    assert set(rows) == set(stems) and len(rows) == 1000, folder
    return rows


def stream(raw, stems):
    return {s: nms([b for b in raw[s] if b.confidence >= .001], .7) for s in stems}


def main():
    start = time.monotonic()
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    checked(past / 'run/frozen-plan.json', plan['historical_plan_sha256'])
    registry = read(checked(past / 'run/registry.json', plan['historical_registry_sha256']))
    prior = registry['P13+ECDet2']
    head = prior['head']
    model = joblib.load(checked(root / head['path'], head['sha256']))
    assert case['method'] == 'TransferExpanded' and model.n_features_in_ == 32 and case['c4_nms'] == .7
    full_rc = {}
    for name, sha in plan['full_ema_checkpoint_sha256'].items():
        report = full / name / 'report.json'
        rep = read(report)
        assert rep['split'] == 'Test1000' and rep['images'] == 1000 and rep['exit_code'] == 0, name
        assert rep['checkpoint_sha256'] == sha and rep['labels_read'] is False and rep['ema_used'] is True, name
        full_rc[name] = dict(report_sha256=P.sha(report), candidate_sha256=rep['candidate_sha256'], checkpoint_sha256=sha)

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
    streams['ECDetFull'] = stream(load_bank(full/'ECDetFull',full_rc['ECDetFull']['candidate_sha256'],stems),stems)
    swapped = {s: [*base[s][:14], nms(rf[s], .7), *base[s][15:]] for s in stems}
    P._S.update(native={**native,'C4':c4},ww=weights,prepared=swapped,r45=streams,jobs={})
    parent_adds = job['r45'] + [['ECDetFull',2]]
    P._S['jobs']['parent'] = (case,parent_adds,job['tau'],model)
    with ZipFile(checked(root/plan['parent_directory']/'results.zip',plan['parent_results_sha256'])) as z:
        assert all(z.read(s+'.txt') == text(P.predict((s,'parent'))[1]) for s in stems[::50])
    print('P13-swap3 20/20 reference TXT matched',time.monotonic()-start)
    left_report, right_report = input_record(LEFT), input_record(RIGHT)
    left = load_bank(root/LEFT["detector"],LEFT["candidate_sha256"],stems)
    archive = load_bank_s0()
    assert set(archive)==set(stems)
    streams['IRX-real']=stream(left,stems)
    assert parent_adds[-1]==['ECDetFull',2]
    adds=parent_adds[:-1]+[['IRX-real',2]]
    total=sum(weights)+sum(case['additions'].values())+sum(w for _,w in adds)
    assert total==46.5 and sum(n=='IRX-real' for n,w in adds)==1
    P._S['jobs']['anchor']=(case,adds,job['tau'],model)
    for i,s in enumerate(stems,1):
        assert P.predict((s,'anchor'))[1]==archive[s], f"Real anchor fused row mismatch: {s}"
        if i%250==0: print("fused original replay",i,flush=True)
    del archive
    right=load_bank(root/RIGHT["detector"],RIGHT["candidate_sha256"],stems)
    counts=Counter()
    bank={}
    P._S['jobs'][SLOT]=(case,adds,job['tau'],model)
    for i,s in enumerate(stems,1):
        pair,stat=merged(left.pop(s),right.pop(s))
        counts.update(stat)
        streams['IRX-real'][s]=pair  # replace, never append twice
        bank[s]=P.predict((s,SLOT))[1]
        if i%250==0: print("paired slot fused",i,flush=True)
    assert len(bank)==1000 and set(bank)==set(stems) and all(len(r)<=100 for r in bank.values())
    cache=out/'paired_s0.json.gz'
    write_predictions(cache,bank)
    atomic(out/'fusion.json',dict(exit_code=0,original_s0_exact_images=1000,
           sources=[left_report,right_report],same_slot="IRX-real x2",pool_weight=total,
           source_weights=adds,head=head,pair_counts=dict(counts),images=len(bank),
           boxes=sum(map(len,bank.values())),prediction_sha256=P.sha(cache),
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
