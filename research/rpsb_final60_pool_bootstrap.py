"""Paired scene bootstrap for declared key cached-pool comparisons.

All positive recipes remain in the report. Key intervals cover the best point
estimate in each context plus the best recipe of each intervention type, with
post-selection bias explicitly recorded. This never optimizes any weights.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'

def main(a):
    root=a.root.resolve(); os.chdir(root)
    sys.path[:0]=[str(root),str(root/'runs/ops/spatial-edge-20261207/inputs/source')]
    import numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from dfine_bootstrap import Prepared
    from research.rpsb_final60_pool import write,sha
    result=P.read(a.results/'summary.json'); spec=P.read(root/'mmd_r38_r39_v16.json')
    stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
    truth,_=E.truth_inputs(root,spec,stems)
    folds=P.read(Ev.checked(root,spec['folds']))['folds']
    scene={r['stem']:r['scene'] for rows in folds for r in rows}; scenes=sorted(set(scene.values()))
    sid=np.array([scenes.index(scene[s]) for s in stems]); ones=np.ones(len(stems),dtype=np.int64)
    draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
    positive=[(k,r) for k,r in result.items() if r.get('delta_pp') and r['delta_pp']['mAP50-95']>0]
    keys=set()
    for group in sorted({r['job']['control'] for _,r in positive}):
        candidates=[(k,r) for k,r in positive if r['job']['control']==group]
        keys.add(max(candidates,key=lambda x:x[1]['metrics']['mAP50-95'])[0])
    for label in sorted({k.split('-')[-1] for k,_ in positive}):
        candidates=[(k,r) for k,r in positive if k.split('-')[-1]==label]
        keys.add(max(candidates,key=lambda x:x[1]['metrics']['mAP50-95'])[0])
    # Actual C3 replacement is a central question even if one replacement is
    # negative. Retain all three V38 contexts and all four fixed-budget mixes.
    keys.update(k for k,r in result.items() if r['job']['version']=='V38' and r['job'].get('replace_c3'))
    for metric in ('AP90','AP95'):
        if positive: keys.add(max(positive,key=lambda x:x[1]['metrics'][metric])[0])
    pairs=set()
    for k in keys:
        r=result[k]; control=r['job']['control']; v=r['job']['version']
        pairs.add((k,control)); pairs.add((k,f'{v}-none-control'))
        suffix=k.split('-')[-1]
        # Attribute multimodal/dual gains at the same family budget to RGB-only.
        comparison={'familyRPSB4':'familyRGB4','familyDual22':'familyRGB4',
                    'familyTrio211':'familyRGB4','addRPSB2':'addRGB2','addDual11':'addRGB2'}.get(suffix)
        if comparison:
            rgb=k.rsplit('-',1)[0]+'-'+comparison
            if rgb in result: pairs.add((k,rgb))
        c3=k.rsplit('-',1)[0]+'-familyC3_4'
        if suffix.startswith('family') and c3 in result and c3!=k:
            pairs.add((k,c3))
    plan={'keys':sorted(keys),'pairs':sorted(pairs),'draws':600,'seed':20261207,'scenes':len(scenes),
          'selection':'best observed positive per context/intervention, positive AP90/AP95 leaders, every V38 fixed-family replacement; descriptive post-selection intervals; no multiplicity correction',
          'source_summary_sha256':sha(a.results/'summary.json')}
    a.out.mkdir(parents=True,exist_ok=True); write(a.out/'plan.json',plan)
    needed=sorted({k for pair in pairs for k in pair}); values={}; points={}
    for name in needed:
        p=a.results/name/'predictions.json.gz'; r=result[name]; assert sha(p)==r['prediction_sha256']
        cache=a.out/(name+'.npz')
        if cache.exists():
            z=np.load(cache); assert str(z['prediction_sha256'])==sha(p)
            values[name]=z['draws']; points[name]=z['point']; continue
        t=time.monotonic(); raw=P.read(p); bank=E.unpack(raw); bank={s:bank[s] for s in stems}
        prep=Prepared(bank,truth,stems); point=prep.evaluate(ones)
        ref=np.array([r['metrics']['by_iou'][f'{.5+.05*i:.2f}'] for i in range(10)])
        assert np.max(np.abs(point-ref))<1e-9,(name,point,ref)
        val=np.array([prep.evaluate(d) for d in draws])
        np.savez(cache,prediction_sha256=sha(p),point=point,draws=val)
        values[name]=val; points[name]=point
        print('BOOT',name,round(time.monotonic()-t,1),flush=True)
    out={}
    indices={'AP50':0,'AP75':5,'AP90':8,'AP95':9}
    for x,y in sorted(pairs):
        d=100*(values[x]-values[y]); pt=100*(points[x]-points[y]); stats={}
        for m,i in [('mAP50-95',None),*indices.items()]:
            z=d.mean(1) if i is None else d[:,i]
            stats[m]={'delta_pp':float(pt.mean() if i is None else pt[i]),
                'ci95_pp':np.percentile(z,[2.5,97.5]).tolist(),'p_positive':float((z>0).mean())}
        out[x+' vs '+y]=stats
    write(a.out/'bootstrap.json',{'plan':plan,'pairs':out,'exit_code':0})
    write(a.out/'complete.json',{'exit_code':0,'banks':len(needed),'pairs':len(pairs)})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
