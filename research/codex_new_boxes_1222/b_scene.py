"""Scene-paired B700 uncertainty for 12-class mAP50-95 using archived pair_rank."""
import json
import gzip
from common import E,OUT,labels,files,index,sha,write,np,time,resources
from landing import split
from box_score import S,RUN

BA = S.mod(S.pin(RUN/'astra-fusion-round3-b1-20261219a-source/b1.py',
    'd637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'b_rank')


def flags(gt,seq):
    claimed=np.zeros((len(gt),10),bool)
    for b in seq:
        candidates=sorted([(j,E.iou(q.xyxy,b.xyxy)) for j,q in enumerate(gt)
                           if q.category==b.category],key=lambda z:-z[1])
        hit=np.zeros(10,bool)
        for c,t in enumerate(E.IOU_THRESHOLDS):
            for j,iou in candidates:
                if iou<t:break
                if not claimed[j,c]:
                    hit[c]=claimed[j,c]=True
                    break
        yield hit


def score(stems,g,w,bank,n):
    ranks=[[] for _ in E.CLASSES]
    for j,s in enumerate(stems):
        seq=E.top_predictions([E.Box(int(c),tuple(q[:4]),q[4]) for c,*q in bank[s]])
        for b,h in zip(seq,flags(g[s],seq)):
            ranks[b.category].append((b.confidence,j,h))
    ap=[]
    for c,r in enumerate(ranks):
        r.sort(key=lambda z:-z[0])
        ids=np.array([z[1] for z in r],dtype=int)
        h=np.array([z[2] for z in r],bool).reshape(-1,10).T
        ap.append(BA.pair_rank(ids,h,w,w@n[:,c],np,lambda:None))
    return np.stack(ap)


def main():
    start=time.monotonic()
    _,b,sc=split()
    g={s:labels(files[index[s]]) for s in b}
    scenes,ix=np.unique([sc[s] for s in b],return_inverse=True)
    assert len(scenes)==290
    w=np.vstack([np.ones(700,int),np.random.default_rng(20261207).multinomial(
        len(scenes),np.full(len(scenes),1/len(scenes)),600)[:,ix]])
    n=np.array([np.bincount([q.category for q in g[s]],minlength=12) for s in b])
    out=dict(classes=list(E.CLASSES),counts=n.sum(0).tolist(),images=len(b),scenes=len(scenes),
             seed=20261207,draws=600,single_pct={},contrasts={})
    a={}
    for name,keys in [('landing','OL'),('transfer','FGSBU'),('direct','R')]:
        folder=OUT/name
        z=S.rd(folder/'result.json')
        for k in keys:
            p=folder/f'{k}.json.gz'
            h=z['seal']['sha'] if k=='R' else S.rd(folder/'sealed.json')['arms'][k]['sha']
            assert sha(p)==h
            raw=score(b,g,w,S.gz(p),n)
            ref=(z['arms'] if name=='landing' else z)[k]
            assert np.allclose(raw[:,0].mean(0),ref['ap_pct'],atol=1e-8,rtol=0)
            a[k]=raw
            out['single_pct'][k]=raw[:,0].mean()
            print(k,out['single_pct'][k],resources(start))
    for new,old in [('L','O')]+[('G',k) for k in 'FSBURO']:
        delta=a[new]-a[old]
        d=delta.mean((0,2))
        classes=delta[:,0].mean(1)
        out['contrasts'][new+'-'+old]=dict(delta_pp=d[0],ci95_pp=np.quantile(d[1:],[.025,.975]).tolist(),
            per_class_pp=classes.tolist(),minus_top_contribution_pp=d[0]-classes.max()/12)
    out['resources']=resources(start)
    write(OUT/'b_scene.json',out)


if __name__=='__main__':
    main()
