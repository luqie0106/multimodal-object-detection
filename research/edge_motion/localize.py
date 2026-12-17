"""A->B paired edge orientation diagnostic. No detector training. No H600."""
from collections import defaultdict
import json
from pathlib import Path
import random
import resource
import sys
import time
import zipfile
import numpy as np
from nullspace import setup, components
from split import get_a


def describe(im,x,y):
    # For a hypothesized vertical edge, summarize the 17 columns around it.
    p = im[y[:,None],x+np.arange(-8,9)]
    d = np.diff(p,axis=1)
    return np.r_[np.log1p(p.std(0)),np.log1p(abs(p).mean(0)),
                 np.log1p(abs(d).mean(0)),np.log1p(np.percentile(abs(d),90,axis=0))]


def collect(root,doc,scene,z,op,seed):
    eligible = [i for i in doc['images'] if (i['width'],i['height'])==(1920,1080)]
    images = random.Random(seed).sample(eligible,160)
    anns = defaultdict(list)
    for a in doc['annotations']:
        anns[a['image_id']].append(a['bbox'])
    rows = []
    stats = []
    for im in images:
        lo,hi,errors = components(op,z.read('visible/'+im['file_name']),check=True)
        stats.append(errors)
        for x,y,w,h in anns[im['id']]:
            if w<16 or h<16 or y<0 or y+h>1080:
                continue
            ys = np.floor((y+h*(np.arange(32)+.5)/32)*1024/1080).astype(int)
            for edge in [x,x+w]:
                if not 16<=edge<=1904:
                    continue
                # Paired +/- examples, same orientation, randomized neither by class nor detection.
                # Direction target: which way from this hypothesized side is the true side?
                for off in (1,2,4):
                    for direction in (-1,1):
                        u = round(edge)-off*direction
                        # Shift control: real, same-image detail 64 source pixels away.
                        other = (u+64 if u<960 else u-64)
                        rows.append((describe(lo,u,ys),describe(hi,u,ys),describe(hi,other,ys),
                                     direction,off,scene[im['id']]))
    a,b,c,y,off,groups = map(np.asarray,zip(*rows))
    return dict(n_images=len(images),scenes=len(set(groups)),sides=len(y)//6,
                max_abs_null=max(v['max_abs_null'] for v in stats),
                max_abs_separable=max(v['max_abs_separable'] for v in stats),
                median_rms_null=float(np.median([v['rms_null'] for v in stats]))), (a,b,c),y,off,groups


def main(root,ann,manifest,archive):
    t = time.monotonic()
    train = json.loads(ann.read_text())
    scene = json.loads((root/'runs/val/mmd-r4a-scene-reviewed.json').read_text())['scene_groups']
    a,ka = get_a(ann,root/'runs/val/mmd-r4a-scene-reviewed.json',manifest)
    kb = {i['id']:scene[Path(i['file_name']).stem] for i in train['images'] if i['id'] not in ka}
    assert len(kb)==700 and not set(ka.values()) & set(kb.values())
    b = dict(train,images=[i for i in train['images'] if i['id'] in kb],
             annotations=[j for j in train['annotations'] if j['image_id'] in kb])
    op = setup()
    with zipfile.ZipFile(archive) as z:
        ra,xa,ya,_,_ = collect(root,a,ka,z,op,121719)
        rb,xb,yb,d,g = collect(root,b,kb,z,op,121720)
    out = {'A':ra,'B':rb}
    scores = {}
    for name,ids in [('visible',(0,)),('null',(1,)),('both',(0,1)),('shift',(0,2))]:
        x = np.column_stack([xa[i] for i in ids])
        val = np.column_stack([xb[i] for i in ids])
        mu,std = x.mean(0),x.std(0)
        x,val = (x-mu)/std,(val-mu)/std
        # Fixed L2 penalty on mean squared error, no B tuning.
        beta = np.linalg.solve(x.T@x+len(x)*.01*np.eye(x.shape[1]),x.T@ya)
        pred = val@beta
        ok = (1+np.sign(pred*yb))/2
        scores[name] = np.array([ok[g==s].mean() for s in sorted(set(g))])
        out[name] = dict(accuracy=float(ok.mean()),scene_avg=float(scores[name].mean()),
                         by_offset={str(k):float(ok[d==k].mean()) for k in [1,2,4]})
    rng = np.random.default_rng(121721)
    draws = rng.integers(len(scores['both']),size=(2000,len(scores['both'])))
    for ref in ['visible','shift']:
        delta = scores['both']-scores[ref]
        out['scene_delta_vs_'+ref] = [float(delta.mean()),*np.quantile(delta[draws].mean(1),[.025,.975]).tolist()]
    out.update(wall_s=time.monotonic()-t,cpu_s=time.process_time(),
               mac_peak_MiB=resource.getrusage(0).ru_maxrss/2**20)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
