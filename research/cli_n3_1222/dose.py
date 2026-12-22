"""Read-only label and dose census. No model fit, scoring or detector calls."""
from pathlib import Path
import hashlib,json,gzip,collections,statistics as st
import e05_competition_eval as E
R=Path('runs/research');D=Path.home()/'.local/share/mmd-q-ssd-20261221'
rp=R/'rp9-b700-20261217a-recovery'
def read(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return json.load(f)
def log(p,n=None):
    with p.open() as f:return [json.loads(next(f)) for _ in range(n)] if n else [json.loads(l) for l in f]
B=read(R/'c3r-20261214a/B.json')
ims={x['id']:(Path(x['file_name']).stem,x['width'],x['height']) for x in B['images']}
gs=collections.defaultdict(list)
for x in B['annotations']:
    if x['iscrowd']:continue
    s,w,h=ims[x['image_id']];l,t,a,b=x['bbox'];gs[s].append(E.Box(x['category_id'],((l+.5*a)/w,(t+.5*b)/h,a/w,b/h)))
scene=read(Path('runs/val/mmd-r4a-scene-reviewed.json'))['scene_groups']
dims={s:(w,h) for s,w,h in ims.values()};win=read(rp/'gt-matches.json.gz')
rows=[];stats=collections.Counter(); gtgap=collections.Counter()
with gzip.open(rp/'native.jsonl.gz','rt') as f:
    for line in f:
        s,bb,order=json.loads(line);w,h=dims[s]
        lookup={v['query']:v for v in bb};used=[set() for _ in range(10)]
        def box(b):
            l,t,u,d=b['xyxy'];return E.Box(b['cls'],((l+u)/2/w,(t+d)/2/h,(u-l)/w,(d-t)/h),b['score'])
        preds=E.top_predictions([box(lookup[j]) for j in order])
        for rank,b in enumerate(preds):
            q=sorted([(i,E.iou(b.xyxy,z.xyxy)) for i,z in enumerate(gs[s]) if b.category==z.category],key=lambda z:-z[1])
            g=0;v=0
            for j,t in enumerate(E.IOU_THRESHOLDS):
                g+=bool(q and q[0][1]>=t)
                i=next((i for i,u in q if u>=t and i not in used[j]),None)
                if i is not None:used[j].add(i);v+=1
            assert v<=g
            rows.append((s,rank,b.category,b.confidence,g,v))
        for j in (0,5,8,9):assert used[j]==set(win[str(E.IOU_THRESHOLDS[j])][s]['native_matched'])
def count(xs):
    d=[r for r in xs if r[4]!=r[5]]
    return dict(n=len(xs),geom_pos=sum(x[4]>0 for x in xs),win_pos=sum(x[5]>0 for x in xs),disagree=len(d),
        scenes=len(set(scene[r[0]] for r in d)),classes=collections.Counter(E.CLASSES[x[2]] for x in d),
        total_geom_slots=sum(x[4] for x in xs),lost_slots=sum(x[4]-x[5] for x in d))
out=dict(RP_B_all=count(rows),RP_B_first10=count([x for x in rows if x[1]<10]),folds=[])
for i in range(5):
    r=sorted([x for x in rows if int(hashlib.sha256(('46/'+str(scene[x[0]])).encode()).hexdigest(),16)%5!=i])
    buckets=collections.defaultdict(list)
    for x in r:buckets[x[2],x[4]].append(x[5])
    out['folds'].append(dict(n=len(r),different=sum(x[4]!=x[5] for x in r),
        changed_by_placebo=sum(sum(x!=y for x,y in zip(v,v[-1:]+v[:-1])) for v in buckets.values())))
a=log(R/'astra-r7-dla-s4-lp8-paired-20261220a-temp-off-r1/fit/updates.jsonl')
assert len(a)==700
out['DLA']=dict(seconds_per_pair_median=st.median(x['paired_update_wall_s'] for x in a),reserved=max(x['actual_reserved_bytes'] for x in a),
    losses_by_175={arm:{k:[st.mean(r['loss'][arm][k] for r in a[j:j+175]) for j in range(0,700,175)] for k in a[0]['loss'][arm]} for arm in a[0]['loss']})
a=log(D/'cli-night-1222/n1-freeanchor/formal/T/steps.jsonl',1400)
assert [r['step'] for r in a]==list(range(1,1401))
out['N1_T_1_1400']=dict(reserved=max(r['reserved'] for r in a),mean_loss_by700=[st.mean(r['loss'] for r in z) for z in (a[:700],a[700:])],
    timing={k:[st.median(r[k] for r in z) for z in (a[4:700],a[700:])] for k in a[0] if 'seconds' in k})
for k,p in [('solo','formal-v4'),('corner','formal-e3')]:
    a=log(next((D/'truncation-1222'/k/p/'train').glob('train-*.jsonl')))
    out[k]={'seconds_per_batch_median':st.median(x['seconds'] for x in a), 'peak_B':max(x['reserved'] for x in a)}
print(json.dumps(out,indent=1))
