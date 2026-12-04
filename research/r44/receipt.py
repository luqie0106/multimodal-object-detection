"""Close R44 from saved evidence and validate the small deployment interface."""
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import r15_score as P
import r38_r39_evaluate as E
from research.r43.analyze import load
from research.r44.expanded import expanded_pool,score_expanded_pool
from research.r44.run import make_pool,contract_checks
from postproc_eval import fuse
from r9_cpu.d2_rt_duplicates_lib import nms
BASE=Path('runs/research/mmd-r44')


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    reports={};records={}
    for attempt in ('architecture-01','decoupled-01','calibrated-01','hybrid-01'):
        folder=BASE/attempt;source=folder/'evidence';r=P.read(source/'report.json')
        assert r['exit_code']==0 and int((folder/'logs/exit_code.txt').read_text())==0
        assert r['test_reads']==r['detector_forwards']==0
        script={'architecture-01':'run','decoupled-01':'decoupled','calibrated-01':'calibrated','hybrid-01':'hybrid'}[attempt]
        assert P.sha(f'research/r44/{script}.py')==r['source_sha256']
        protocol_name='protocol' if script=='run' else script+'_protocol'
        assert P.sha(f'research/r44/{protocol_name}.json')==r['protocol_sha256']
        for n,d in r['results'].items():assert P.sha(source/(n+'.json.gz'))==d['prediction_sha256']
        for d in r.get('model_records',r.get('models',[])):assert P.sha(d['path'])==d['sha256']
        checks=P.read(source/'contract_checks.json');assert checks['exit_code']==0
        stderr=(folder/'logs/stderr.log').read_text(errors='replace')
        bad=[s for s in stderr.splitlines() if any(x in s for x in ('Traceback','Error:','Exception:','AssertionError'))];assert not bad,bad
        records[attempt]=dict(report_sha256=P.sha(source/'report.json'),checks=checks,
            logs={p.name:dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in (folder/'logs').glob('*') if p.is_file()},
            warnings=sum('Warning:' in s for s in stderr.splitlines()),exit_code=0)
        reports[attempt]=r
    cal=reports['calibrated-01'];assert len(cal['models'])==110 and not cal['torch_imported']
    assert P.sha('research/r44/calibrated_ops.py')==cal['calibrated_ops_sha256']
    for j,rec in enumerate(cal['shard_reports']):
        f=BASE/'calibrated-01/evidence'/f'shard-{j}'
        for name,key in [('coverage.npz','coverage_sha256'),('calibrated_oof.npz','calibrated_oof_sha256')]:assert P.sha(f/name)==rec['score'][key]
        with np.load(f/'candidates.npz',allow_pickle=False) as z:count=len(z['table'])
        with np.load(f/'calibrated_oof.npz',allow_pickle=False) as z:assert len(z['scores'])==count and np.isfinite(z['scores']).all()
    # Deployment scoring parity against every saved TransferExpanded prediction.
    first=BASE/'architecture-01/evidence';spec=P.read('mmd_r38_r39_v16.json');pool={}
    for j in range(4):pool.update(E.unpack(P.read(first/f'shard-{j}/pool.json.gz')))
    stems=list(pool);refs=E.unpack(P.read(first/'TransferExpanded.json.gz'))
    fold={r['stem']:j for j,f in enumerate(P.read(E.checked(Path('.'),spec['folds']))['folds']) for r in f}
    streams=E.baseline_streams(spec);r6=load(streams[16],stems);r7=load(streams[17],stems);heads=[joblib.load(r['path']) for r in spec['heads']]
    t=time.monotonic()
    for s in stems:assert score_expanded_pool(pool[s],r6[s],r7[s],heads[fold[s]])==refs[s],s
    seconds=time.monotonic()-t
    # Rebuild only four deterministic image pools to check the entry's source wiring.
    sample=[P.read(first/f'shard-{j}/report.json')['stems'][0] for j in range(4)]
    per=[load(r,sample) for r in streams]
    bestrec=next(r for r in P.read('research/round8/box_inputs.json')['banks'] if r['name']=='Best')
    raw={n:load(r,sample) for n,r in {'Best':bestrec,'C3':{'path':'runs/ops/r38-c3/endpoint/candidates.json.gz'},'C4':{'path':'runs/incoming/r43-c4/endpoint/candidates.json.gz'}}.items()}
    for s in sample:
        pp=[b[s] for b in per]+[nms(raw[n][s],.7) for n in ('C3','Best','C4')]
        fused=fuse(pp,.75,[r['weight'] for r in streams]+[4,4,4])
        rows,kind=expanded_pool(fused,nms(raw['C4'][s],.9),nms(raw['Best'][s],.7),32.5)
        assert rows==pool[s]
        old,oldkind=make_pool(fused,nms(raw['C4'][s],.9),nms(raw['Best'][s],.7),32.5)
        assert rows==old and np.array_equal(kind,oldkind)
    production=P.read('runs/ops/r43-production/delivery/complete.json');preserved={}
    for v,r in production['versions'].items():
        for n,key in [('results.zip','results_sha256'),('project_version.zip','project_sha256')]:
            p=Path('runs/ops/r43-production/delivery')/v/n;assert P.sha(p)==r[key];preserved[str(p)]=r[key]
    for name,attempt in [('initial','architecture-01'),('decoupled','decoupled-01'),('calibrated','calibrated-01'),('hybrid','hybrid-01')]:P.write(out/(name+'.json'),reports[attempt])
    P.write(out/'receipt.json',dict(attempts=records,preserved_production=preserved,
        deployment_parity=dict(saved_pool_scoring_exact_images=len(stems),end_to_end_pool_rebuild_images=len(sample),
            saved_pool_scoring_seconds=seconds,scope='Cached box CPU scoring and four pool rebuilds; no detector forwards, full-training model or Test production validation',
            source_sha256=P.sha('research/r44/expanded.py'),exit_code=0),
        sources={str(p):P.sha(p) for p in Path('research/r44').glob('*') if p.is_file()},
        saved_arrays={str(p):dict(bytes=p.stat().st_size,sha256=P.sha(p)) for attempt in reports for p in (BASE/attempt/'evidence').rglob('*.npz')},
        automatic_submission=False,detector_forwards=0,test_reads=0,exit_code=0))
    P.write(out/'manifest.json',{p.name:dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in out.glob('*.json')})
    print(out/'receipt.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    with threadpool_limits(limits=1):main(p.parse_args().output)
