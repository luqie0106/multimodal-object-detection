"""One metadata-only constrained split; not a new blind data source."""
from analyze import ROOT, metadata, summary, load, dump, digest
from collections import Counter
from hashlib import sha256
from time import perf_counter
import json
import resource
import sys
import traceback
import warnings

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds


def solve(ids, m, rows, cfg, evaluation):
    ids=set(ids); scenes=sorted({m['scenes'][s] for s in ids}); idx={s:i for i,s in enumerate(scenes)}
    # Columns: images, scenes, 360p, 12 object counts, 12 class presences, 3 size counts.
    features=np.zeros((len(scenes),30))
    for s in ids:
        i=idx[m['scenes'][s]]; features[i,0]+=1; features[i,1]=1; features[i,2]+=m['dims'][s]==[640,360]
    for r in rows:
        if r['stem'] not in ids: continue
        i=idx[r['scene']]; c=r['category']; features[i,3+c]+=1; features[i,15+c]=1
        features[i,27+['small','medium','large'].index(r['band'])]+=1
    total=features.sum(axis=0); fraction=cfg['target_fraction'] if evaluation else cfg['nested_training_fraction']
    target=total*fraction; n=len(scenes); p=len(total)
    # Binary scene selectors, positive and negative deviations.
    c=np.r_[np.array([int(sha256(('R30:'+s).encode()).hexdigest()[:8],16)/2**32 for s in scenes])*1e-7,
            1/np.maximum(target,1),1/np.maximum(target,1)]
    eq=np.c_[features.T,-np.eye(p),np.eye(p)]
    lower=np.zeros(p); upper=total.copy()
    if evaluation:
        lower[0],upper[0]=cfg['evaluation_images']; lower[1]=cfg['evaluation_scenes_min']
        lower[2],upper[2]=cfg['evaluation_low_resolution_images']
        lower[3:15]=np.maximum(cfg['evaluation_class_objects_min_absolute'],np.ceil(total[3:15]*cfg['evaluation_class_objects_min_fraction']))
        upper[3:15]=np.floor(total[3:15]*cfg['evaluation_class_objects_max_fraction'])
        lower[15:27]=cfg['evaluation_class_scenes_min']; upper[15:27]=total[15:27]-cfg['training_class_scenes_min']
    else:
        lower[0]=target[0]-20; upper[0]=target[0]+20
        lower[15:27]=4
    ub=np.r_[np.ones(n),np.full(2*p,np.inf)]
    if evaluation: ub[:n][features[:,0]>cfg['evaluation_scene_image_cap']]=0
    options={'time_limit':60,'mip_rel_gap':.01,'threads':2,'random_seed':30}
    with warnings.catch_warnings(record=True) as ww:
        warnings.simplefilter('always')
        res=milp(c,integrality=np.r_[np.ones(n),np.zeros(2*p)],bounds=Bounds(np.zeros(n+2*p),ub),
                 constraints=[LinearConstraint(eq,target,target),LinearConstraint(np.c_[features.T,np.zeros((p,2*p))],lower,upper)],options=options)
    if res.x is None: raise RuntimeError(str(res.message))
    mask=np.rint(res.x[:n]).astype(bool); achieved=features[mask].sum(axis=0)
    assert np.all(achieved>=lower-1e-7) and np.all(achieved<=upper+1e-7)
    selected={s for s,b in zip(scenes,mask) if b}
    result=sorted(s for s in ids if m['scenes'][s] in selected)
    return result,{'status':int(res.status),'message':res.message,'objective':float(res.fun),'mip_gap':float(res.mip_gap),
        'warnings':[str(w.message) for w in ww],'achieved':achieved.tolist(),'target':target.tolist(),
        'forced_training_large_scenes':[{ 'scene':s,'images':int(features[i,0])} for i,s in enumerate(scenes) if evaluation and features[i,0]>cfg['evaluation_scene_image_cap']]}


out=ROOT/'runs/research/mmd-r30-astra/E05'; out.mkdir(exist_ok=False)
t=perf_counter(); code=0
try:
    cfg=load(ROOT/'research/r30/protocol.json'); sp=load(ROOT/'research/r30/split_protocol.json')
    m,labels,rows,hashes=metadata(cfg); all_ids=m['train']+m['holdout']
    ev,erec=solve(all_ids,m,rows,sp,True)
    tr=sorted(set(all_ids)-set(ev)); small,srec=solve(tr,m,rows,sp,False)
    assert not {m['scenes'][s] for s in ev}&{m['scenes'][s] for s in tr}
    assert set(small)<=set(tr)
    result={'evaluation':summary(ev,rows,m),'larger_training':summary(tr,rows,m),'smaller_training':summary(small,rows,m),
            'solver_eval':erec,'solver_nested':srec,'historical_h600_in_eval':len(set(ev)&set(m['holdout'])),
            'note':'Proposed group-excluded evaluation, not historically unseen; all trained parents/teachers must exclude evaluation groups. Large scenes are not evaluated.'}
    dump(out/'summary.json',result); dump(out/'split_proposal.json',{'evaluation':ev,'larger_training':tr,'smaller_training':small})
    print(json.dumps(result,indent=2))
except Exception:
    code=1; traceback.print_exc()
finally:
    dump(out/'run.json',{'exit_code':code,'seconds':perf_counter()-t,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        'source_sha256':digest(__file__),'analysis_source_sha256':digest(ROOT/'research/r30/analyze.py'),
        'protocol_sha256':digest(ROOT/'research/r30/split_protocol.json'),'manifest_sha256':digest(ROOT/'runs/val/mmd-r26-local/data/manifest.json'),
        'outputs':{p.name:digest(p) for p in out.iterdir() if p.is_file()}})
    (out/'exit_code.txt').write_text(str(code)+'\n')
raise SystemExit(code)
