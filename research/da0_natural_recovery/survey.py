"""DA-0: one approved natural-exposure support audit; no forward or scoring."""
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

CPU0, WALL0 = time.process_time(), time.monotonic()
ROOT = Path.cwd()
JOB = Path(__file__).resolve().parent.parent
BASE = 'runs/research/'
SRC = {
    'A': (BASE+'c3r-20261214a/A.json', '69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'),
    'B': (BASE+'c3r-20261214a/B.json', '3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'),
    'F0': (BASE+'r19-lf-e0-20261215a/inputs/B.json', '75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
    'R': (BASE+'r20-lgf-20261215a/R/B.json.gz', 'a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
    'D': (BASE+'r20-lgf-20261215a/D/B.json.gz', '51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
    'scenes': ('runs/val/mmd-r4a-scene-reviewed.json', '2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'),
}
npa = None


def load(key):
    name, digest = SRC[key]
    raw = (ROOT/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('input hash: '+key)
    return json.loads(gzip.decompress(raw) if name.endswith('.gz') else raw)


def stats():
    return time.process_time()-CPU0, time.monotonic()-WALL0


class CostStop(Exception):
    pass


def within(cpu_need=0., wall_need=0.):
    cpu, wall = stats()
    if cpu + cpu_need + 20. > 180. or wall + wall_need + 30. > 300.:
        raise CostStop(f'used {cpu:.3f} core-s / {wall:.3f} wall-s; need {cpu_need:.3f} / {wall_need:.3f} plus reserves')


def image_scope(key, groups):
    a = load(key)
    cats = tuple(x['name'] for x in sorted(a['categories'],key=lambda x:x['id']))
    if tuple(sorted(x['id'] for x in a['categories'])) != tuple(range(12)):
        raise ValueError('category contract: '+key)
    images = {x['id']:x for x in a['images']}
    meta = {}
    for i, m in images.items():
        name = Path(m['file_name'])
        if name.name != m['file_name'] or name.stem in meta or min(m['width'],m['height'])<=0:
            raise ValueError('image scope: '+key)
        meta[name.stem] = m
    gt = {n:[] for n in meta}
    seen = set()
    for row in a['annotations']:
        c = row['category_id']
        m = images[row['image_id']]
        W,H = m['width'],m['height']
        x,y,w,h = row['bbox']
        if not (0<=c<12 and w>0 and h>0 and all(map(math.isfinite,(x,y,w,h))) and row['id'] not in seen):
            raise ValueError('GT identity/geometry: '+key)
        clip = (max(x,0.),max(y,0.),min(x+w,W),min(y+h,H))
        if clip[0]>=clip[2] or clip[1]>=clip[3]:
            raise ValueError('GT outside original frame: '+key)
        seen.add(row['id'])
        gt[Path(m['file_name']).stem].append((c,clip,(x/W,y/H,(x+w)/W,(y+h)/H)))
    assert len(meta)==len(images)==700
    assert (len(a['annotations']),len({groups[n] for n in meta}))==({'A':(5093,318),'B':(5296,290)}[key])
    return cats,meta,gt


def opportunities(meta,gt):
    uses = {s:npa.zeros(len(items),dtype='float64') for s,items in gt.items()}
    for key in ('F0','R','D'):
        obj=load(key)
        bank=obj.get('rows',obj)
        if set(bank)!=set(meta):
            raise ValueError('raw bank domain: '+key)
        for s, rows in bank.items():
            b=npa.asarray(rows,dtype='float64').reshape((-1,6))
            if len(b)>300 or not npa.isfinite(b).all() or not npa.all((b[:,0].astype(int)==b[:,0])&(b[:,0]>=0)&(b[:,0]<12)):
                raise ValueError('native raw row validity: '+key)
            b=b[(b[:,5]>=.001)&(b[:,3]>0)&(b[:,4]>0)]
            left=b[:,1:3]-b[:,3:5]/2
            right=b[:,1:3]+b[:,3:5]/2
            areas=b[:,3]*b[:,4]
            for i,(c,_,xyxy) in enumerate(gt[s]):
                sel=b[:,0]==c
                if not sel.any():
                    continue
                a=npa.asarray(xyxy); lap=npa.maximum(0.,npa.minimum(right[sel],a[2:])-npa.maximum(left[sel],a[:2])).prod(axis=1)
                use=(lap/(areas[sel]+(a[2]-a[0])*(a[3]-a[1])-lap)).max()
                uses[s][i]=max(uses[s][i],use)
        del obj, bank
        within()
    result={s:[row for row,score in zip(gt[s],uses[s]) if .50<=score<.90] for s in gt}
    count=Counter('no50' if m<.50 else 'has90' if m>=.90 else 'strict_gap' for v in uses.values() for m in v)
    return result,count


def lum(tile):
    q=tile.astype(npa.int32)
    return ((299*q[:,:,0]+587*q[:,:,1]+114*q[:,:,2]+500)//1000).ravel()


def q90q10(hist):
    s=hist.cumsum()
    n=int(s[-1])
    assert n>0
    return int(s.searchsorted((9*n+9)//10))-int(s.searchsorted((n+9)//10))


def describe_tile(rgb, ir, clean):
    y=lum(rgb)
    n=y.size
    lo=int(npa.count_nonzero(y<=8)); hi=int(npa.count_nonzero(y>=247))
    if clean:
        if (lo+hi)*20>n or q90q10(npa.bincount(y,minlength=256))<24:
            return ''
        photo='clean'
    else:
        photo='low' if 2*lo>n else 'high' if 2*hi>n else ''
        if not photo:
            return ''
    z=lum(ir); z=z[z>8]
    if 5*z.size<4*n or q90q10(npa.bincount(z,minlength=256))<24:
        return '.'
    return photo


def pixel_summary(row, objects, clean):
    from PIL import Image
    root=ROOT/'datasets/Train2000'
    W,H=row['width'],row['height']
    frames=[]
    for stream in ('visible','infrared'):
        with Image.open(root/stream/row['file_name']) as im:
            if im.size!=(W,H) or im.getexif().get(274,1)!=1:
                raise ValueError(f'original size/orientation mismatch in {stream}')
            frames.append(npa.asarray(im.convert('RGB'),dtype=npa.uint8))
    memo={}
    for c,box,_ in objects:
        x1,y1,x2,y2=box
        sa=Counter()
        for y in range(32*(math.floor(y1)//32),math.ceil(y2),32):
            for x in range(32*(math.floor(x1)//32),math.ceil(x2),32):
                yr=min(y+32,H); xr=min(x+32,W)
                xy=(x,y)
                if xy not in memo:
                    memo[xy]=describe_tile(frames[0][y:yr,x:xr], frames[1][y:yr,x:xr],clean)
                label=memo[xy]
                if label:
                    hit=(min(x2,xr)-max(x1,x))*(min(y2,yr)-max(y1,y))
                    sa[label]+=hit
                    if x==0 or y==0 or xr==W or yr==H:
                        if label!='.':
                            sa['border']+=hit
        area=(x2-x1)*(y2-y1)
        a,b,cx=sa['clean'],sa['low'],sa['high']
        area_good=a+b+cx
        yield c, area_good>=area/2, area_good+sa['.']>=area/2, ('clean' if clean else 'low' if b>=area/2 else 'high' if cx>=area/2 else 'mixed'), sa['border']>0


def bucket(m):
    return (m['width'],m['height'],Path(m['file_name']).suffix.lower())


def run_pixels(key,meta,events,groups):
    by=defaultdict(list)
    for n,objects in events.items():
        if objects:
            by[bucket(meta[n])].append(n)
    # The order is based only on original image metadata and a fixed identity hash.
    qs={k:deque(sorted(v,key=lambda s:hashlib.sha256(('da0-v1/'+s).encode()).digest())) for k,v in sorted(by.items())}
    order=[]
    while any(qs.values()):
        for k,q in qs.items():
            if q:
                order.append((k,q.popleft()))
    times=defaultdict(list); out=Counter(); g=defaultdict(set)
    dims=defaultdict(Counter); signs=defaultdict(Counter)
    covered_scene=set()
    for i,(k,n) in enumerate(order,1):
        before=stats(); out['images']+=1
        for c,supported,photo,kind,border in pixel_summary(meta[n],events[n],key=='A'):
            out['GT_evaluated']+=1; dims[f'{k[0]}x{k[1]}']['GT_evaluated']+=1
            out['photo_opportunity']+=int(photo)
            if supported:
                covered_scene.add(groups[n]); g[c].add(groups[n])
                out['supported']+=1
                out['support_touches_border_grid']+=int(border)
                dims[f'{k[0]}x{k[1]}']['supported']+=1
                signs[c][kind]+=1
        after=stats()
        if i<=32:
            times[k].append(tuple(b-a for a,b in zip(before,after)))
        within()
        if i==min(32,len(order)):
            rem=Counter(kx for kx,_ in order[i:])
            if any(kx not in times for kx in rem):
                raise CostStop('unmeasured image stratum exhausts pilot; no extrapolation')
            projection=[1.20*sum(nr*float(npa.mean([t[j] for t in times[kx]])) for kx,nr in rem.items()) for j in (0,1)]
            within(*projection)
    assert out['GT_evaluated']==sum(map(len,events.values()))
    return dict(counts=dict(out),scene_count=len(covered_scene),
                classes={c:dict(instances=sum(signs[c].values()),scenes=len(g[c]),signs=dict(signs[c])) for c in range(12)},
                sizes={d:dict(v) for d,v in dims.items()},
                pilot={str(k):dict(pairs=len(v),cpu_s=sum(x[0] for x in v),wall_s=sum(x[1] for x in v)) for k,v in times.items()})


def main(r):
    global npa
    assert not os.environ.get('CUDA_VISIBLE_DEVICES','unhidden') and len(os.sched_getaffinity(0))==1
    import numpy
    npa=numpy
    groups=load('scenes')['scene_groups']
    ca,ma,ga=image_scope('A',groups); cb,mb,gb=image_scope('B',groups)
    assert ca==cb and not ({groups[s] for s in ma}&{groups[s] for s in mb})
    a_cls=Counter(); ag=defaultdict(set)
    for s, vv in ga.items():
        for c,_,_ in vv:
            a_cls[c]+=1;ag[c].add(groups[s])
    common={c for c,v in a_cls.items() if v>=50 and len(ag[c])>=15}
    r['common_classes']=[ca[c] for c in sorted(common)]
    be,b0=opportunities(mb,gb)
    r['B_raw_denominators']=b0
    b=run_pixels('B',mb,be,groups);r['B']=b
    b_cls={c for c in common if b['classes'][c]['scenes']>=5}
    r['B_passing_common_classes']=[cb[c] for c in sorted(b_cls)]
    if b['counts'].get('supported',0)<60 or b['scene_count']<30 or len(b_cls)<3:
        return 'STOP_B_SUPPORT'
    a=run_pixels('A',ma,ga,groups);r['A']=a
    a_ok={c for c in b_cls if a['classes'][c]['scenes']>=5 and a['classes'][c]['instances']>=10}
    r['A_and_B_passing_common_classes']=[ca[c] for c in sorted(a_ok)]
    if a['counts'].get('supported',0)<120 or a['scene_count']<40 or len(a_ok)<3:
        return 'STOP_A_SUPPORT'
    return 'PASS_PROPOSAL_ONLY'


if __name__=='__main__':
    r={'source':os.environ['FROZEN_SHA'],'input_sha256':{k:h for k,(_,h) in SRC.items()},'gpu_s':0}
    code=0
    try:
        r['decision']=main(r)
    except CostStop as e:
        r.update(decision='STOP_COST',error=str(e))
    except Exception as e:
        code=1
        r.update(decision='ENGINEERING_STOP',error=repr(e))
    cpu,wall=stats()
    r.update(cpu_process_s=cpu,wall_process_s=wall,exit_code=code)
    with (JOB/'survey.result.json').open('x') as f:
        json.dump(r,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')
    print(r['decision'],flush=True)
    sys.exit(code)
