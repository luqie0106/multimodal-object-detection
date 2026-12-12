"""Train2000 only. Run under the resource guard from the repository root (no inference).
A repeated label between visually static clips is a proxy, not independent ground truth."""
import sys, json, math, gzip, io, time, hashlib, os, resource
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from zipfile import ZipFile
assert os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getpriority(os.PRIO_PROCESS, 0) == 19
import numpy as np
from PIL import Image
root = Path(os.environ.get('MMD_ROOT', Path.cwd()))
sys.path.insert(0, str(root))
import e05_competition_eval as E
started=time.monotonic()
base=Path(__file__).resolve().parent
out=base/'B_results.json'
assert not out.exists()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def readrows(d): return {k:[E.Box(c,tuple(b),s) for c,*b,s in v] for k,v in d.items()}
def ratio(x): return float(np.mean(x)) if len(x) else None
def mad(x):
    if not len(x): return None
    x=np.asarray(x)
    return float(1.4826*np.median(np.abs(x-np.median(x))))
def size(b,wh):
    a=b.xywh[2]*b.xywh[3]*wh[0]*wh[1]
    return 'small' if a<32**2 else 'medium' if a<96**2 else 'large'
def err(b,p):
    return tuple(s*(v-u)/d for s,u,v,d in zip((-1,-1,1,1),b.xyxy,p.xyxy,b.xywh[2:]*2))
ts=(.75,.85,.9,.95)
spec=rd(root/'mmd_r38_r39_v16.json')
paths={k:root/spec[k]['path'] for k in ('manifest','truth','folds','dimensions')}
assert all(sha(p)==spec[k]['sha256'] for k,p in paths.items())
stems=[p.stem for p in E.validation_images(paths['manifest'],Path('.'))]
H=set(stems)
scene_h={r['stem']:r['scene'] for fold in rd(paths['folds'])['folds'] for r in fold}
assert H==set(scene_h)
gtref=readrows(json.loads(gzip.decompress(paths['truth'].read_bytes()))['truth'])
draft_path=root/'runs/val/mmd-r4a-scene-draft/scene_split.draft.json'
draft=rd(draft_path); links=draft['visual_links']; scene=draft['scene_groups']
labels=root/'runs/data/r11-ir-uint8/Train2000/labels'
gt={s:E.read_labels(labels/(s+'.txt'))[0] for s in scene}
assert len(gt)==2000 and sum(map(len,gt.values()))==14417
assert sum(len(gt[s]) for s in H)==4028 and all(gt[s]==gtref[s] for s in H)
dims=rd(root/'runs/val/mmd-r26-local/data/manifest.json')['dims']
assert all(dims[s]==v for s,v in rd(paths['dimensions']).items() if s in H)
frozen={'P2E2':'bad2f3f74ac570b9d6f6c877d829e68394c411389bfee2fd4b675db6db89e52a',
        'P13E2':'fc88e8a49c6ce3b41ea725a8a453f8d423f84f816babfd763a6b53c12d7986b1'}
meta={'assets':{k:sha(p) for k,p in paths.items()},'pools':frozen,'draft':sha(draft_path),'source':sha(__file__),'scorer':sha(root/'e05_competition_eval.py'),
      'links':len(links),'protocol':'1ca96d3:docs/MMD_free_research_20261211.md:45-67','label_copy':'R30 audit/R11 exact labels + H600 equality',
      'proxy':'native grayscale; no image warp; directed static MAE<=2, NCC>=.98, unordered pair dedup; strict sensitivity both crops MAE<=1 + unique feasible same-class match in each direction',
      'limits':'Stationary appearance != proven same identity. No model-based relabel, true omission rate, AP ceiling, causal noise fraction or claim of IID. Counts below 200 in either main size band stop the inferred decomposition.'}
def test(u,v,box):
    H,W=u.shape
    x1,y1,x2,y2=box.xyxy
    rx=(x2-x1)*W*.10+4; ry=(y2-y1)*H*.10+4
    roi=np.s_[max(0,int(y1*H-ry)):min(H,math.ceil(y2*H+ry)),max(0,int(x1*W-rx)):min(W,math.ceil(x2*W+rx))]
    x=u[roi].astype(np.float32); y=v[roi].astype(np.float32)
    if not x.size: return 0
    mae=float(np.mean(np.abs(x-y),dtype='float64'))
    if mae>2: return 0
    x-=x.mean(dtype='float64'); y-=y.mean(dtype='float64')
    denom=math.sqrt(float(np.sum(x*x,dtype='float64'))*float(np.sum(y*y,dtype='float64')))
    if not denom or np.sum(x*y,dtype='float64') < .98*denom: return 0
    return 2 if mae<=1 else 1
z=ZipFile(Path.home()/'Downloads/Train2000.zip')
imgs={Path(k).stem.casefold():k for k in z.namelist() if Path(k).parent.as_posix()=='visible' and k.lower().endswith(('.jpg','.png','.jpeg'))}
assert set(imgs)==set(gt)
@lru_cache(24)
def gray(s):
    with Image.open(io.BytesIO(z.read(imgs[s]))) as im:
        assert list(im.size)==dims[s]
        return np.asarray(im.convert('L'))
per=defaultdict(Counter); pairs=[]; maybe=defaultdict(list); linked=set(); counts=Counter()
for nn,(a,b) in enumerate(links):
    if dims[a]!=dims[b]: counts['unequal_dims']+=1; continue
    linked.update([a,b])
    assert scene[a]==scene[b]
    ax,by=gray(a),gray(b); A,B=gt[a],gt[b]
    ab=[test(ax,by,g) for g in A]; ba=[test(by,ax,g) for g in B]
    counts['all_directed_gt']+=len(A)+len(B)
    counts['static_directed_gt']+=sum(bool(x) for x in ab+ba)
    if not any(ab+ba): continue
    counts['links_any_static']+=1
    # One-to-one greedy by descending IoU. Do not assign a contested label to the omission set.
    elig=sorted([(-E.iou(x.xyxy,y.xyxy),i,j) for i,x in enumerate(A) for j,y in enumerate(B)
                 if x.category==y.category and E.iou(x.xyxy,y.xyxy)>=.30])
    ca,cb=Counter(i for _,i,_ in elig),Counter(j for _,_,j in elig)
    used_a=set(); used_b=set()
    for neg,i,j in elig:
        if i in used_a or j in used_b: continue
        used_a.add(i); used_b.add(j)
        if ab[i] or ba[j]:
            g,h=A[i],B[j]
            pairs.append((a,i,b,j,-neg,max(ab[i],ba[j])==2,min(ab[i],ba[j])==2 and ca[i]==cb[j]==1,
                          size(g,dims[a]),E.CLASSES[g.category],scene[a],err(g,h)))
    for s,t,X,Y,st,used,cand in ((a,b,A,B,ab,used_a,ca),(b,a,B,A,ba,used_b,cb)):
        for i,g in enumerate(X):
            if not st[i]:continue
            cc=per[E.CLASSES[g.category]];cc['static_directed']+=1
            if i in used: cc['matched']+=1
            elif cand[i]: cc['contested']+=1
            elif any(E.iou(g.xyxy,h.xyxy)>=.5 and g.category!=h.category for h in Y): cc['other_class_at_50']+=1
            else:
                cc['unmatched_candidate']+=1
                if t in H and g.category in (4,8): maybe[t,g.category].append((g,st[i]))
    if nn%250==0: print(nn,time.monotonic()-started,flush=True)
meta.update(counts=counts,gray_cache=gray.cache_info()._asdict(),linked_h600=len(H&linked))
gray.cache_clear();z.close()
def brief(z):
    vals=[p[4] for p in z]
    sc=Counter(p[9] for p in z)
    return {'pairs':len(z),'frames':len({s for p in z for s in (p[0],p[2])}),'scenes':len(sc),'largest_scene_n':max(sc.values(),default=0),
            'near_copy_iou_gt_999':sum(x>.999 for x in vals),'median_iou':float(np.median(vals)) if vals else None,
            'ge':{str(t):ratio([x>=t for x in vals]) for t in ts},'mad_scale_edge_diff':mad([x for p in z for x in p[10]])}
groups={k:[p for p in pairs if p[7]==k] for k in ('small','medium','large')}
groups.update({k:[p for p in pairs if p[8]==k] for k,n in Counter(p[8] for p in pairs).items() if n>=50})
groups['all']=pairs
result={'meta':meta,'directional_unmatched_not_true_rates':dict(per),
        'pairs':{k:{'primary':brief(z),'mae1':brief([p for p in z if p[5]]),'strict':brief([p for p in z if p[6]])} for k,z in groups.items()}}
eligible=min(len(groups[k]) for k in ('medium','large'))>=200
result['gate']='sensitivity_only' if eligible else 'STOP_lt200_in_medium_or_large'
def fpcheck(rows,cat):
    rows=sorted(rows,key=lambda z:-z[0])
    last=max((i for i,r in enumerate(rows) if r[1]=='tp'),default=-1)
    def stats(part):
        bg=[x for x in part if x[1]=='bg']
        return dict(predictions=len(part),fp=sum(x[1]!='tp' for x in part),bg=len(bg),bg_linked=sum(x[2] in linked for x in bg),
                    bg_neighbor_gt_iou50_static=sum(x[3]>0 for x in bg),bg_neighbor_gt_iou50_mae1=sum(x[3]==2 for x in bg))
    return {'all':stats(rows),'through_last_tp':stats(rows[:last+1])}
def summarize_model(rows):
    v=[r[1] for r in rows]
    return {'n_gt':len(rows),'n_match_50':sum(x>=.5 for x in v),
            'one_to_one_coverage':{str(t):ratio([r[3][i] for r in rows]) for i,t in enumerate(ts)},
            'score_match_50_mad':mad([u for r in rows if r[1]>=.5 for u in r[2]]),
            'best_gtwise_mad':mad([u for r in rows if r[4]>=.5 for u in r[5]]),
            'best_gtwise_coverage':{str(t):ratio([r[4]>=t for r in rows]) for t in ts}}
def transfers(z,pick):
    transfer={}
    for a,i,b,j,q,one,strict,*_ in z:
        for s,k,t,l in [(a,i,b,j),(b,j,a,i)]:
            if (s,k) not in pick: continue
            box=pick[s,k]
            # One equally weighted image/GT; choose lexicographically first partner, never by overlap or outcome.
            if (s,k) not in transfer or (t,l)<transfer[s,k][0]:
                transfer[s,k]=((t,l),E.iou(gt[s][k].xyxy,box.xyxy),E.iou(gt[t][l].xyxy,box.xyxy),q,scene[s])
    vals=list(transfer.values())
    return dict(unique_matched_h600_gt=len(vals),scenes=len({x[4] for x in vals}),
        switches={str(t):dict(pass_both=sum(x>=t and y>=t for _,x,y,q,_ in vals),fail_both=sum(x<t and y<t for _,x,y,q,_ in vals),
                              pass_fail=sum(x>=t and y<t for _,x,y,q,_ in vals),fail_pass=sum(x<t and y>=t for _,x,y,q,_ in vals),
                              agree_labels_model_below_both=sum(q>=t and max(x,y)<t for _,x,y,q,_ in vals)) for t in (.9,.95)})
def scenario(z,rows):
    # Pre-registered sensitivity model, NOT an AP bound. Random +/- signs integrated over 16 patterns.
    from itertools import product
    from collections import defaultdict
    tg=defaultdict(list); mw=defaultdict(list)
    for p in z: tg[p[9]].append(p[10])
    for r in rows: mw[r[0]].append(r)
    marks=sorted(set(tg)|set(mw)); rng=np.random.default_rng(20261212)
    dd=np.array([x for k in marks for x in tg[k]])
    if len(dd)<1 or not rows: return None
    residual=np.array([v[2] for k in marks for v in mw[k] if v[1]>=.5])
    if not len(residual): return None
    pred=np.array([v[3] for k in marks for v in mw[k]])
    cut=np.arange(len(marks))
    si=np.repeat(cut,[len(tg[k]) for k in marks]); sj=np.repeat(cut,[len(mw[k]) for k in marks])
    sk=np.repeat(cut,[sum(v[1]>=.5 for v in mw[k]) for k in marks])
    counts=np.zeros((len(dd),len(ts)))
    for sign in product((-1,1),repeat=4):
        l,t,r,b=(dd*np.array(sign)/np.sqrt(2.)).T
        ia=np.maximum(0,1+np.minimum(0,l)+np.minimum(0,r))*np.maximum(0,1+np.minimum(0,t)+np.minimum(0,b))
        area=np.maximum(0,1+l+r)*np.maximum(0,1+t+b)
        counts+=( (ia/(1+area-ia))[:,None]>=ts)/16.
    def metrics(w):
        i=np.repeat(np.arange(len(dd)),w[si]); j=np.repeat(np.arange(len(pred)),w[sj]); u=np.repeat(np.arange(len(residual)),w[sk])
        if not len(i) or not len(j) or not len(u):return np.full(7,np.nan)
        sa=mad(dd[i])/math.sqrt(2); sr=mad(residual[u]); v=counts[i].mean(0)
        return [sa,sa*sa/(sr*sr) if sr>0 else np.nan,*v,v[2]-pred[j,2].mean()]
    central=metrics(np.ones(len(marks),dtype=int))
    boot=np.array([metrics(np.bincount(rng.integers(len(marks),size=len(marks)),minlength=len(marks))) for _ in range(1000)])
    lo,hi=np.nanquantile(boot,[.025,.975],axis=0)
    return {k:[float(a) if np.isfinite(a) else None for a in s] for k,s in zip(('naive_sigma','scale_squared_ratio','C75','C85','C90','C95','gap90'),zip(central,lo,hi))}
for name,digest in frozen.items():
    fn=base/(name+'.json.gz')
    assert sha(fn)==digest
    preds=readrows(json.loads(gzip.decompress(fn.read_bytes())))
    assert set(preds)==H
    pick={}; records=[]; tracked={4:[],8:[]}
    for s in stems:
        X=gt[s]; ranked=E.top_predictions(preds[s]); used={t:set() for t in (.5,*ts)}; best=[(0,None) for _ in X]
        for b in ranked:
            ious=[E.iou(b.xyxy,g.xyxy) for g in X]
            own=sorted((i for i,g in enumerate(X) if g.category==b.category),key=lambda i:-ious[i])
            for i in own:
                if ious[i]>best[i][0]:best[i]=(ious[i],b)
            for t in used:
                idx=next((i for i in own if ious[i]>=t and i not in used[t]),None)
                if idx is not None: used[t].add(idx)
                if t==.5:
                    if idx is not None: pick[s,idx]=b
                    if b.category in tracked:
                        kind='tp' if idx is not None else 'bg' if max(ious,default=0)<.1 else 'fp'
                        alt=max((l for g,l in maybe[s,b.category] if E.iou(g.xyxy,b.xyxy)>=.5),default=0) if kind=='bg' else 0
                        tracked[b.category].append((b.confidence,kind,s,alt))
        for i,g in enumerate(X):
            b=pick.get((s,i)); v,h=best[i]
            records.append((scene[s],E.iou(g.xyxy,b.xyxy) if b else 0.,err(g,b) if b else (),[i in used[t] for t in ts],
                            v,err(g,h) if h else (),size(g,dims[s]),E.CLASSES[g.category]))
    result[name]={'audit':{E.CLASSES[c]:fpcheck(r,c) for c,r in tracked.items()},'bands':{}}
    for k,z in groups.items():
        rows=[r for r in records if k=='all' or k in r[6:]]
        report=summarize_model(rows)
        report['same_prediction_other_label']=transfers(z,pick)
        report['strict_transfer']=transfers([p for p in z if p[6]],pick)
        if eligible and k not in ('all','small'):
            report['assumption_only_estimate_CI95']=scenario(z,rows)
        result[name]['bands'][k]=report
    del preds
meta.update(python=sys.version.split()[0],numpy=np.__version__,elapsed=time.monotonic()-started,
            peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
print(result['gate'],{k:len(z) for k,z in groups.items()},meta['elapsed'],flush=True)

