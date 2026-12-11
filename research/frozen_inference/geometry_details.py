"""Bounded candidate geometry/score detail supplement to A; no fusion rerun or parameter selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,time,signal
from pathlib import Path
import numpy as np
from replay import load,streams

def main(a):
    start=time.monotonic();cpu=time.process_time()
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('A geometry supplement 180s')));signal.alarm(180)
    d=load(a);ss0,_=streams(d);ss1,_=streams(d,True)
    from r9_cpu.util import same_class_iou
    counts={str(t):dict(high_flip_rows=0,near_duplicate_geometry=0,near_duplicate_with_score_change=0,different_geometry_already_covered_GT=0,different_geometry_newly_covered_GT=0) for t in (.90,.95)}
    for s in d['stems']:
        gt=d['truth'][s];old=sum([bank[s] for _,bank,_ in ss0],[]);flip=sum([bank[s] for n,bank,_ in ss1 if n.endswith('_flip')],[])
        mat=same_class_iou(gt,flip);oldq=d['E'].quality(gt,old)
        oldxy=np.asarray([b.xyxy for b in old]);oldcl=np.array([b.category for b in old]);oldsc=np.array([b.confidence for b in old])
        for t in (.9,.95):
            c=counts[str(t)]
            for i in np.where((mat>=t).any(1))[0]:
                b=flip[int(i)];c['high_flip_rows']+=1
                near=(oldcl==b.category)&(np.abs(oldxy-np.array(b.xyxy)).max(1)<=1/1024)
                if near.any():
                    c['near_duplicate_geometry']+=1;c['near_duplicate_with_score_change']+=int(np.min(np.abs(oldsc[near]-b.confidence))>1e-6)
                elif ((mat[i]>=t)&(oldq<t)).any():c['different_geometry_newly_covered_GT']+=1
                else:c['different_geometry_already_covered_GT']+=1
    result=dict(statistics=counts,definition='Near-duplicate = same class and max normalized xyxy distance <=1/1024; score changed = no near-duplicate score within 1e-6. Candidate counts are not unique GT counts.',wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,gpu_forwards=0,exit_code=0)
    (a.out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    # Reuse the loaded frozen banks for C's requested missing-geometry accounting; no fusion or forwards.
    O=ROOT=a.root/'runs/ops/frozen-inference-20261211'
    if (O/'C-score-smallmedium/results.json').exists():
        tick=time.monotonic();ccpu=time.process_time()
        from score import coverage
        E=d['E'];P=d['P'];rt=P.read(O/'C-route/route-smallmedium.json');raw=E.unpack(P.read(O/'C-view/candidates.json.gz'))
        local={s:[] for s in d['stems']}
        for r in rt:local[r['stem']]+=raw[r['id']]
        preds={n:E.unpack(P.read(O/'C-score-smallmedium'/(n+'.json.gz'))) for n in ('A-original','B-arbitrate','C-local-coordinate')}
        ss,_=streams(d,True)
        available={s:sum([bank[s] for _,bank,_ in ss],[])+preds['A-original'][s] for s in d['stems']}
        cov=coverage(d,available,local,preds,'A-original')
        extra=dict(coverage=cov,existing_definition='Union of all original+flip pre-WBF inputs and existing final strong-pool coordinates; all mapped local candidates before identity gating.',wall_s=time.monotonic()-tick,cpu_s=time.process_time()-ccpu,exit_code=0,gpu_forwards=0)
        (O/'C-coverage.json').write_text(json.dumps(extra,indent=2));print('C COVERAGE',json.dumps(extra),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--views',type=Path,required=True);p.add_argument('--closeout',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
