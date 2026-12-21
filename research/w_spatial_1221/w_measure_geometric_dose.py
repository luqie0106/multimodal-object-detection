from collections import Counter
import json,os,time
from pathlib import Path
import resource
import numpy as np
from w_driver import A,C,ARMS,verify_source
from spatial import axes,small,transport
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
verify_source()
s=time.monotonic();d=C.fit_source().data()
seen=Counter();active=Counter();flips=Counter();areas={a:{q:[] for q in ('small','other')} for a in ARMS}
by_c={a:{str(c):[] for c in range(12)} for a in ARMS}
for n in range(7000,8400):
    rows,ff=A.sampler(d,n)
    assert len(rows)==len(ff)==2
    for (im,ys),flip in zip(rows,ff):
        i=im['id']; seen[i]+=1
        b=np.asarray(ys,dtype=np.float32)[:,1:].copy()
        if flip:b[:,0]=1-b[:,0]
        b=b.astype(np.float64); active_b=small(b)
        if not active_b.any() or (i+n//700)%2:continue
        active[i]+=1;flips[int(flip)]+=1
        for a in ARMS:
            m=axes(b,a); assert m is not None
            p=transport(b,m)
            lo,hi=p[:,:2]-.5*p[:,2:],p[:,:2]+.5*p[:,2:]
            assert len(p)==len(b) and np.all(p[:,2:]>0) and np.all(lo>=-1e-7) and np.all(hi<=1+1e-7)
            ratio=p[:,2:].prod(1)/b[:,2:].prod(1)
            areas[a]['small'].extend(ratio[active_b]); areas[a]['other'].extend(ratio[~active_b])
            for y,v,g in zip(ys,ratio,active_b):
                if g:by_c[a][str(y[0])].append(v)
assert len(seen)==1400 and set(seen.values())=={2}
eligible={im['id'] for im,ys in d if small(np.asarray(ys,dtype=np.float32)[:,1:]).any()}
assert set(active)==eligible and set(active.values())=={1}
def agg(d):
    x=np.asarray(d,dtype=np.float64)
    return dict(n=len(x),p10=float(np.quantile(x,.1)),median=float(np.median(x)),p90=float(np.quantile(x,.9)),enlarged=int(np.count_nonzero(x>1))) if len(x) else {'n':0}
effect={a:dict(by_category={c:agg(v) for c,v in by_c[a].items()},**{k:agg(v) for k,v in areas[a].items()}) for a in ARMS}
print(json.dumps(dict(outcome='W_ANALYTICAL_SOURCE_DOSE_TRAIN1400_ONLY',
                      exposures=sum(seen.values()),warped_per_arm=len(active),real_flipped_warped=flips[1],
                      effect=effect,geometry_only_not_AP=True,h600_images_or_labels_read=0,gpu=False,
                      wall_s=time.monotonic()-s,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                 allow_nan=False,sort_keys=True,indent=1),flush=True)
