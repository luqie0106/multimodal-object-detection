"""Join exact winning native rows to raw proposal, predicted mode and GT."""
from pathlib import Path
import json,time,gzip
from common import np,torch,write,sha,index,files,labels,E,resources
from landing import C,A,split,match,cov,SIZE,CODER,clip_boxes_to_image,box_convert
from measure import sealed,TH,count,boot_score
from conditional import O

def winners(g,bank):
    # Stable one-to-one order of E05. Return indices in the published bank.
    boxes=[E.Box(int(c),tuple(v[:4]),v[-1]) for c,*v in bank]
    ids={id(b):i for i,b in enumerate(boxes)}
    w=np.full((len(g),10),-1,dtype=int)
    for b in E.top_predictions(boxes):
        order=sorted([(j,E.iou(q.xyxy,b.xyxy)) for j,q in enumerate(g) if q.category==b.category],
                     key=lambda z:-z[1])
        for c,t in enumerate(TH):
            for j,iou in order:
                if iou<t:break
                if w[j,c]<0:
                    w[j,c]=ids[id(b)]
                    break
    return w

def lineage(g,bank,raw):
    a,r,p,mode=raw
    t=np.array([b.xyxy for b in g])
    cat=np.array([b.category+1 for b in g])
    scale=np.array([1024.,576.]*2)
    prop=C.iou(t,p.numpy()/scale)
    q=clip_boxes_to_image(CODER.decode_single(r,p).reshape(-1,13,4),SIZE)
    raw_box=box_convert(q.double(),'xyxy','cxcywh').numpy()/scale
    prob=a.softmax(1).numpy()
    ci=np.stack([C.iou(row[None,:],q[:,c].numpy()/scale)[0] for row,c in zip(t,cat)])
    ai=C.iou(t,q[:,1:].reshape(-1,4).numpy()/scale)
    win=winners(g,bank)
    tp=win>=0
    from_low,part,context,ambiguous=[np.zeros_like(tp) for _ in range(4)]
    for v in np.unique(win[tp]):
        c,x,y,b,h,s=bank[v]
        j=int(c)+1
        ids=np.flatnonzero((prob[:,j]==s)&(raw_box[:,j]==[x,y,b,h]).all(1))
        assert len(ids)
        if len(ids)!=1:
            ambiguous|=win==v
            continue
        u=ids[0]
        from_low|=(win==v)&(prop[:,u,None]<.5)
        if mode[u,j-1]==1:part|=win==v
        if mode[u,j-1]==2:context|=win==v
    any_p,same=cov(g,bank)
    def ok(a):return a.max(1)[:,None]>=TH
    assert not (tp&~same).any()
    return dict(proposal=ok(prop),decoded_any=ok(ai),decoded_same=ok(ci),
        floor_same=ok(ci*(prob[:,cat].T>.001)),published_any=any_p,published_same=same,
        tp=tp,no_regular=tp&~ok(prop)[:,:1],low_source=from_low,part=part,context=context,
        low_correct_mode=from_low&(part|context),ambiguous=ambiguous)

def main():
    tic=time.monotonic()
    _,names,sc=split()
    banks=sealed(O,names)
    p=A/'O.json.gz'
    assert sha(p)==json.loads((A/'sealed.json').read_bytes())['arms']['O']['sha']
    banks['O']=json.loads(gzip.decompress(p.read_bytes()))
    g={s:labels(files[index[s]]) for s in names}
    scenes,ix=np.unique([sc[s] for s in names],return_inverse=True)
    w=np.vstack([np.ones(len(names),int),np.random.default_rng(20261207).multinomial(
        len(scenes),np.full(len(scenes),1/len(scenes)),300)[:,ix]])
    n=np.array([np.bincount([q.category for q in g[s]],minlength=12) for s in names])
    old={k:C.load(k) for k in 'FRD'}
    old['F']=old['F']['rows']
    strict=~np.concatenate([cov(g[s],sum([v[s] for v in old.values()],[]))[0] for s in names if g[s]])
    del old
    res=dict(images=len(names),scenes=len(scenes),gt=int(n.sum()),draws=300,arms={},pairs={})
    hits={}
    boot={}
    for k in 'OANQ':
        bank=banks[k]
        pred={s:[E.Box(int(c),tuple(v[:4]),v[-1]) for c,*v in bank[s]] for s in names}
        ap=E.score_competition(g,pred)
        h=hits[k]=np.concatenate([match(g[s],pred[s]) for s in names if g[s]])
        boot[k]=boot_score(names,g,w,bank,n)
        assert np.allclose(boot[k][:,0].mean(0),[100*v for v in ap['by_iou'].values()],rtol=0,atol=1e-8)
        res['arms'][k]=dict(pct=100*ap['mAP50-95'],by_iou=boot[k][:,0].mean(0).tolist(),
                            per_class=boot[k][:,0].mean(1).tolist(),tp=count(h),strict_tp=count(strict&h))
        print(k,res['arms'][k]['pct'],resources(tic))
    entries={k:[] for k in 'ANQ'}
    for s in names:
        if not g[s]:continue
        raw=torch.load(O/'pre'/(s+'.pt'),weights_only=True)
        for k in entries:entries[k].append(lineage(g[s],banks[k][s],raw[k]))
    for k,r in entries.items():
        a={key:np.concatenate([u[key] for u in r]) for key in r[0]}
        assert np.array_equal(a['tp'],hits[k])
        res['arms'][k].update(stages={key:count(v) for key,v in a.items()},
            gains_vs_O={key:count(v&~hits['O']&hits[k]) for key,v in a.items()},
            strict_gains_vs_O={key:count(v&~hits['O']&hits[k]&strict) for key,v in a.items()})
    for k,b in [('N','O'),('A','O'),('N','A'),('N','Q'),('Q','O')]:
        delta=(boot[k]-boot[b]).mean((0,2))
        res['pairs'][k+'-'+b]=dict(delta_pp=delta[0],ci95_pp=np.quantile(delta[1:],[.025,.975]).tolist(),
             gains=count(hits[k]&~hits[b]),losses=count(hits[b]&~hits[k]))
    res['resources']=resources(tic)
    write(O/'report.json',res)
    print('COMPLETE',res['pairs']['N-O'],resources(tic))
if __name__=='__main__': main()
