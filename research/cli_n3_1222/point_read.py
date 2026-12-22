"""Read-only B700 decomposition at the actual .50 native winners, never substitute GT in a scorer."""
import json,gzip,hashlib,math,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
import e05_competition_eval as E
R=Path('runs/research');B=R/'c3r-20261214a/B.json';RP=R/'rp9-b700-20261217a-recovery';D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-rp9-lineage-1222'
def get(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
audit=get(D/'audit.json')
for k in ['gt-matches.json.gz','native.jsonl.gz','adapt_cls.pth','rp9.py']:
    assert hashlib.sha256((RP/k).read_bytes()).hexdigest()==audit['hashes'][k]
assert hashlib.sha256(B.read_bytes()).hexdigest()=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
meta=get(B); ims={a['id']:a for a in meta['images']};gt=defaultdict(list)
for a in meta['annotations']:
    if not a['iscrowd']:
        x,y,w,h=a['bbox'];gt[Path(ims[a['image_id']]['file_name']).stem].append((a['category_id'],[x,y,x+w,y+h]))
scene=get(Path('runs/val/mmd-r4a-scene-reviewed.json'))['scene_groups']
m=get(RP/'gt-matches.json.gz'); data=[]; neg=Counter()
with gzip.open(RP/'native.jsonl.gz','rt') as f:
    for line in f:
        key,preds,keep=json.loads(line);pairs=m['0.5'][key]['match_detail']['native'];lookup={p['query']:p for p in preds}
        sel=[lookup[k] for k in keep]; assert len(sel)==len(preds)
        used={j for j,u in pairs.values()}
        for j,p in enumerate(sel):
            if j in used:continue
            u=max((E.iou(b,p['xyxy']) for c,b in gt[key] if c==p['cls']),default=0.)
            neg['duplicate' if u>=.5 else 'near' if u>=.25 else 'far']+=1
        for i,(j,u) in pairs.items():
            i=int(i);c,b=gt[key][i];p=sel[j];q=p['xyxy']
            assert c==p['cls'] and abs(E.iou(b,q)-u)<1e-7
            x,y,X,Y=b;l,t,r,d=q;w=X-x;h=Y-y;dx=(l+r-x-X)/2;dy=(t+d-y-Y)/2
            dw=(r-l-w)/2;dh=(d-t-h)/2
            def iou(a):return E.iou(b,a)
            short_x=w<h
            v=dict(short_x=short_x,c=E.CLASSES[c],scene=scene[key],iou=u,score=p['score'],aspect=max(w,h)/min(w,h),
                w0miss=i not in m['0.75'][key]['W0_covered'],miss=i not in m['0.75'][key]['native_matched'],
                center=iou([x-dw,y-dh,X+dw,Y+dh]),extent=iou([x+dx,y+dy,X+dx,Y+dy]),
                short=iou([x,t,X,d] if short_x else [l,y,r,Y]),long=iou([l,y,r,Y] if short_x else [x,t,X,d]),
                short_log=math.log((r-l)/w if short_x else (d-t)/h),long_log=math.log((d-t)/h if short_x else (r-l)/w),
                short_center=abs(dx/w if short_x else dy/h),long_center=abs(dy/h if short_x else dx/w))
            data.append(v)
assert len(data)==3778 and len(data)+sum(neg.values())==61799
def summary(rows):
    return dict(n=len(rows),scenes=len(set(r['scene'] for r in rows)),classes=dict(Counter(r['c'] for r in rows)),
        median={k:round(st.median(x[k] for x in rows),5) for k in ('iou','score','short_log','long_log','short_center','long_center')},
        over_short=sum(r['short_log']>0 for r in rows),under_long=sum(r['long_log']<0 for r in rows),
        single_box_cross75={k:sum(x['iou']<.75<=x[k] for x in rows) for k in ('center','extent','short','long')})
out={'FP50_published':dict(neg),'matched50':summary(data)}
for group in ('all','elongated','compact','wide','tall'):
    z=[r for r in data if {'all':True,'elongated':r['aspect']>=2,'compact':r['aspect']<2,
        'wide':r['aspect']>=2 and not r['short_x'],'tall':r['aspect']>=2 and r['short_x']}[group]]
    out[group]={'matched50':summary(z),'also_miss75':summary([r for r in z if r['miss']]),'also_miss75_and_W0_miss75':summary([r for r in z if r['miss'] and r['w0miss']])}
print(json.dumps(out,indent=1))
