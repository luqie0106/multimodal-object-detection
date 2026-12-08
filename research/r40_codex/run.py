"""Two fixed mechanism interventions on historical image-held-out predictions."""
import os
import sys
from pathlib import Path
if os.name != 'nt' or not __debug__:
    raise RuntimeError('Windows CPU with assertions required')
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
THREAD_KEYS = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')
for key in THREAD_KEYS:
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
from collections import Counter
from datetime import datetime, timezone
import time
import numpy as np
import psutil
from threadpoolctl import threadpool_limits, threadpool_info
import r32_astra as M
import r33_score as S
from research.r35_astra.run import trace
from r34_anchor import anchor_union
from r9_cpu.util import same_class_iou
for key in THREAD_KEYS:
    os.environ[key] = '1'
P, R, Box = M.P, M.R, M.Box
PROC = psutil.Process()
TS = (.5,.75,.9,.95)

def guard():
    assert 'torch' not in sys.modules
    if psutil.virtual_memory().available < 2*2**30 or PROC.memory_info().rss > 1800*2**20:
        raise RuntimeError('CPU study resource budget exceeded')

def quality(gt, rows):
    mat = same_class_iou(gt, rows)
    return mat.max(0) if len(rows) else np.zeros(len(gt))

def transition(gt, before, after):
    a,b = quality(gt,before),quality(gt,after)
    return {str(t):dict(gained=int(sum((a<t)&(b>=t))),lost=int(sum((a>=t)&(b<t)))) for t in TS}

def run(out):
    start = time.monotonic()
    protocol = P.read(Path(__file__).with_name('protocol.json'))
    pins = {}
    def check(path,digest):
        pins[str(path)] = M.require_hash(path,digest)
    for path,digest in S.PINS.items(): check(path,digest)
    # Pinned historical roots; no writes through historical study APIs.
    for key,path in [('code','r31_astra.py'),('config','r31_astra_config.json'),
                     *((k,S.R31/'evidence'/f'{k}.json') for k in ('split','build','paired'))]:
        check(path,M.CFG['r31_'+key])
    d,ss,gt,names,weights,local = M.base()
    fid,groups = M.folds(d)
    witnesses,witness_reports = M.witness_inputs(ss)
    x = P.read_candidate_rows(S.R28/'final/candidates.json.gz',ss)
    xr = P.read(S.R28/'final/report.json')
    assert xr['h600_training_overlap'] is False
    assert xr['candidate_sha256'] == pins[str(S.R28/'final/candidates.json.gz')]
    v16,rec = S.load_reference(M,check,'V16',ss)
    v17path = S.R31/'predictions/RealCredit.json.gz'
    check(v17path,M.CFG['references']['RealCredit'])
    v17 = R.unpack(R.read(v17path))
    cases = dict(old_x_raw={},old_x_nms={},V17=v17,V16=v16,old_x_anchor={},v16_x_coordinate_only={})
    weights = [*weights,.5,.5,4]
    assert len(weights)==19 and sum(weights)==20.5
    counts,trans = Counter(),Counter()
    for i,s in enumerate(ss):
        guard()
        nx = R.nms(x[s],.7)
        native = M.submit(nx,0)
        cases['old_x_raw'][s] = M.submit(x[s],0)
        cases['old_x_nms'][s] = native
        union,detail = anchor_union(x[s],v17[s],details=True)
        cases['old_x_anchor'][s] = union
        counts.update(detail)
        overlap = same_class_iou(nx,v17[s])
        retained_overlap = same_class_iou(native,v17[s])
        blocked = overlap.max(1)>=.5 if len(nx) else np.zeros(len(v17[s]),bool)
        retained_blocked = retained_overlap.max(1)>=.5 if native else np.zeros(len(v17[s]),bool)
        counts['v17_rows'] += len(v17[s])
        counts['v17_rows_blocked_by_any_native_anchor'] += int(blocked.sum())
        counts['v17_rows_blocked_only_by_discarded_anchor'] += int((blocked & ~retained_blocked).sum())
        qa,qv = quality(gt[s],nx),quality(gt[s],v17[s])
        qb = quality(gt[s],[b for b,mask in zip(v17[s],blocked) if mask])
        for t in TS:
            counts['GT_v17_hit_all_native_miss_'+str(t)] += int(((qv>=t)&(qa<t)).sum())
            counts['GT_blocked_v17_hit_all_native_miss_'+str(t)] += int(((qb>=t)&(qa<t)).sum())
        per = M.base_per(d,s,names,local)+[R.nms(b[s],.7) for b in witnesses]+[nx]
        full,clusters = trace(per,weights)
        assert full == M.fuse(per,.75,weights), ('WBF replay',s)
        lookup = {}
        for b,c in zip(full,clusters):
            key = (b.category,b.xywh)
            assert key not in lookup, ('ambiguous cluster coordinates',s)
            lookup[key] = c
        replaced = []
        for b in v16[s]:
            member = lookup[(b.category,b.xywh)]
            xm = [r for r in member if int(r[3])==18]
            if xm:
                r = max(xm,key=lambda r:r[1])
                x1,y1,x2,y2 = r[4:]
                nb = Box(b.category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),b.confidence)
                counts['v16_selected_rows_with_x_member'] += 1
                counts['v16_rows_coordinate_changed'] += int(nb.xywh != b.xywh)
            else: nb = b
            replaced.append(nb)
        assert [(b.category,b.confidence) for b in replaced] == [(b.category,b.confidence) for b in v16[s]]
        cases['v16_x_coordinate_only'][s] = replaced
        for label,a,b in [('old_x_to_anchor',native,union),('V16_to_x_coordinate',v16[s],replaced)]:
            for t,vals in transition(gt[s],a,b).items():
                for k,v in vals.items(): trans[label+'_'+t+'_'+k] += v
        counts['wbf_replay_images'] += 1
    # Release original banks before scoring. No models loaded or fitted.
    del d['banks'],local,witnesses,x
    results = {}
    novel = set(R.read(d['index']['h600']['scene_slices']['path'])['novel'])
    for name,rows in cases.items():
        guard()
        path = out/(name+'.json.gz')
        R.cache(path,rows)
        metrics = P.score_metrics(R,gt,rows)
        if name == 'V16':
            assert all(abs(metrics[k]-rec['metrics'][k])<1e-12 for k in R.KEYS)
        slices = {}
        for label,subset in [('novel',[s for s in ss if s in novel]),('shared',[s for s in ss if s not in novel])]:
            slices[label] = dict(images=len(subset),metrics=P.score_metrics(R,{s:gt[s] for s in subset},{s:rows[s] for s in subset}))
        results[name] = dict(metrics=metrics,slices=slices,prediction_path=str(path),prediction_sha256=P.sha(path),rows=sum(map(len,rows.values())))
    result = dict(protocol=protocol,utc=datetime.now(timezone.utc).isoformat(),results=results,counts=dict(counts),transitions=dict(trans),
        verified_sha256=pins,r14_assets=d['index']['h600'],old_x_model=xr,witness_reports=witness_reports,
        sources_sha256={str(p):P.sha(p) for p in [Path(__file__),Path(__file__).with_name('protocol.json'),Path(__file__).with_name('launch.ps1'),Path('research/r35_astra/run.py'),Path('r34_anchor.py'),Path('postproc_eval.py')]},
        resource=dict(numeric_threads=threadpool_info(),workers=0,priority=str(PROC.nice()),peak_wset=PROC.memory_info().peak_wset,torch_imported='torch' in sys.modules),
        seconds=time.monotonic()-start,exit_code=0,
        limitations='Post-feedback mechanism replication, not fresh blind selection. Historical H600 image holdout, shared scenes and extensive model/recipe selection. Coordinate intervention freezes original scores that depend on original geometry. No online component causality or new production recipe.')
    guard()
    P.write(out/'report.json',result)
    print('completed fixed attribution; report='+str(out/'report.json'))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    PROC.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    args.output.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=1):
        assert all(t['num_threads']<=1 for t in threadpool_info())
        run(args.output)
