"""Post-seal E05 and mechanism diagnostics. Counts indexed by GT, not causal assignments."""
import sys,json,time,gzip
from pathlib import Path
from common import torch, np, E, labels, files, index, write, sha, resources
from landing import match,cov,split,C,CODER,clip_boxes_to_image,SIZE,A
from infra import subset
from b_scene import score as boot_score

ROOT=Path(__file__).resolve().parents[1]
TH=np.array(E.IOU_THRESHOLDS)
def count(x):return x.sum(0).astype(int).tolist()

def stages(truth,raw,bank):
    a,r,p=raw
    t=np.array([b.xyxy for b in truth]).reshape(-1,4)
    c=np.array([b.category+1 for b in truth],int)
    scale=np.array([1024,576]*2)
    q=clip_boxes_to_image(CODER.decode_single(r,p),SIZE)
    valid=((q[:,2:]-q[:,:2])>=.01).all(1).numpy()
    pp=C.iou(t,p.numpy()/scale)
    b=C.iou(t,q.numpy()/scale)
    probs=a.softmax(1).numpy()
    def cover(x):return x.max(1)[:,None]>=TH
    source=cov(truth,bank)
    return dict(proposal=cover(pp),decoded=cover(b),top_including_bg=cover(b*(probs.argmax(1)==c[:,None])),
                correct_above_floor=cover(b*(probs[:,c].T>.001)*valid),
                native_any=source[0],native_same=source[1])

def sealed(folder,stems):
    rec=json.loads((folder/'sealed.json').read_bytes())
    assert rec['images']==len(stems) and not rec['labels_read']
    b={}
    for k,v in rec['arms'].items():
        path=folder/(k+'.json.gz')
        assert sha(path)==v['sha256']
        b[k]=json.loads(gzip.decompress(path.read_bytes()))
        assert set(b[k])==set(stems)
    return b

def main(tag):
    tic=time.monotonic()
    _,bs,sc=split()
    assert set(bs)=={Path(x['file_name']).stem for x in C.load('B')['images']}
    ir=tag=='ir'
    folder=ROOT/'ir' if ir else ROOT/'out'/tag
    names=sorted(subset()) if ir else bs
    if ir:
        shards=[json.loads((folder/f'shard-{i}.json').read_bytes()) for i in range(4)]
        assert sum(z['images'] for z in shards)==290
        banks={k:{} for k in ['O','V','I','M','OV','OI','OM']}
        for s in names:
            row=torch.load(folder/(s+'.pt'),weights_only=True)
            assert row['key']==s
            for k in banks:banks[k][s]=row['banks'][k]
    else:
        banks=sealed(folder,names)
    path=A/'O.json.gz'
    assert sha(path)==json.loads((A/'sealed.json').read_bytes())['arms']['O']['sha']
    parent=json.loads(gzip.decompress(path.read_bytes()))
    assert all(banks['O' if ir else 'F'][s]==parent[s] for s in names)
    g={s:labels(files[index[s]]) for s in names}
    scenes,ix=np.unique([sc[s] for s in names],return_inverse=True)
    assert len(scenes)==290
    w=np.vstack([np.ones(len(names),int),np.random.default_rng(20261207).multinomial(
        len(scenes),np.full(len(scenes),1/len(scenes)),300)[:,ix]])
    n=np.array([np.bincount([q.category for q in g[s]],minlength=12) for s in names])
    result=dict(images=len(names),scenes=len(scenes),gt=int(n.sum()),classes=E.CLASSES,counts=n.sum(0).tolist(),
                parent_equal=True,folds={k:v[1] for k,v in C.P.items()},arms={},pairs={},thresholds=TH.tolist())
    old={k:C.load(k) for k in 'FRD'}
    old['F']=old['F']['rows']
    before=np.concatenate([cov(g[s],sum([v[s] for v in old.values()],[])) for s in names if g[s]],axis=1)
    del old
    strict=~before[0]
    result['frd_no_any']=count(strict)
    result['frd_no_same']=count(~before[1])
    parts={k:[] for k in banks}
    for s in names:
        if not g[s]:continue
        raw=torch.load((folder if ir else folder/'pre')/(s+'.pt'),weights_only=True)
        if ir:raw=raw['raw']
        for k in banks:
            r=raw[k] if k in raw else tuple(torch.cat(pair) for pair in zip(raw['O'],raw[k[1]]))
            parts[k].append(stages(g[s],r,banks[k][s]))
    hits,st,boot={},{},{}
    for k,bank in banks.items():
        pred={s:[E.Box(int(c),tuple(v[:4]),v[-1]) for c,*v in bank[s]] for s in names}
        ap=E.score_competition(g,pred)
        hits[k]=h=np.concatenate([match(g[s],pred[s]) for s in names if g[s]])
        st[k]=m={f:np.concatenate([v[f] for v in parts[k]]) for f in parts[k][0]}
        assert not (h&~m['native_same']).any()
        m['one_to_one']=h
        m['lost_floor_or_size']=m['decoded']&~m['correct_above_floor']
        m['lost_publication']=m['correct_above_floor']&~m['native_same']
        result['arms'][k]=dict(pct=100*ap['mAP50-95'],by_iou=[100*v for v in ap['by_iou'].values()],
            per_class={c:100*v['AP50-95'] for c,v in ap['per_class'].items()},
            stages={f:count(z) for f,z in m.items()},strict={f:count(z&strict) for f,z in m.items()},
            wrong_only_tp=count(h&before[0]&~before[1]))
        print(k,result['arms'][k]['pct'],count(h),resources(tic))
    out=folder/'metrics.json'
    if not out.exists():write(out,result)
    for k,bank in banks.items():
        boot[k]=boot_score(names,g,w,bank,n)
        assert np.allclose(boot[k][:,0].mean(0),result['arms'][k]['by_iou'],rtol=0,atol=1e-8)
    pairs=[('OI','OV'),('OI','OM'),('OI','O'),('OV','O'),('I','V'),('I','M')] if ir else [
            (k,'F') for k in banks if k!='F']+[('J','D'),('J','K'),('J','S'),('D','K')]
    for a,b in pairs:
        if not (a in banks and b in banks):continue
        d=(boot[a]-boot[b]).mean((0,2))
        plus=hits[a]&~hits[b]
        minus=hits[b]&~hits[a]
        r=dict(delta_pp=float(d[0]),ci95_pp=np.quantile(d[1:],[.025,.975]).tolist(),
               gains=count(plus),losses=count(minus),strict_gains=count(plus&strict),
               strict_losses=count(minus&strict),unique_vs_reference_same=count(hits[a]&~st[b]['native_same']),
               unique_vs_reference_any=count(hits[a]&~st[b]['native_any']))
        if ir and a.startswith('O'):
            r['gains_also_source_tp']=count(plus&hits[a[1]])
            r['gains_lacking_source_same']=count(plus&~st[a[1]]['native_same'])
        result['pairs'][a+'-'+b]=r
    result['draws']=300
    result['resources']=resources(tic)
    write(folder/'report.json',result)
    print('COMPLETE',[(k,r['delta_pp'],r['ci95_pp']) for k,r in result['pairs'].items()],resources(tic))
if __name__=='__main__':main(sys.argv[1])
