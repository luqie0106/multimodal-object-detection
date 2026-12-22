"""Post-diagnostic B700 test. No E5 or H600 features, no fusion.
12-class E05 mAP50-95 is primary. Is G better than plain affine calibration
and than using the same set of COCO response channels without their identities?
Same A700-only O classifier across all arms, 5 passes x 140 batches of five.
"""
import sys
import gzip
import json
from common import (torch,nn,F,np,sha,write,OUT,D,Path,files,index,labels,E,random,
                    advance,restore,checkpoint,time,resources,os)
from landing import split,load,assign,match,cov,setup as cls_setup,INPUTS as CLS
from region import Geometry,expert_input,disk,d,W,SIZE

A = OUT/'transfer'
SOURCE = OUT/'landing/epoch-10.pt'
INPUTS = dict(source=sha(Path(__file__)),classifier=sha(SOURCE),original=CLS,
              region=sha(D/'src/region.py'),batch=5,epochs=5)


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.zeros(80,4))
        self.slope=nn.Parameter(torch.zeros(4))
        self.bias=nn.Parameter(torch.zeros(4))

    def forward(self,u,delta):
        v=(u*self.weight).sum(1)+delta*(1+self.slope)+self.bias
        return v[:,None,:].expand(-1,13,-1)


def setup():
    torch.manual_seed(46)
    model=nn.ModuleDict(dict(G=Geometry(),S=Geometry(),B=Geometry(),U=Shared()))
    return model,torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)


def inputs(r):
    t,s=expert_input(r['experts'],index[r['key']])
    return dict(G=t,S=s,B=torch.zeros_like(t),U=t)


def fit(first,last):
    tic=time.monotonic()
    a,b,_=split()
    model,opt=setup()
    hist=[]
    if first:
        z=restore(A/f'epoch-{first}.pt',model,opt,INPUTS)
        assert z['steps']==140*first
        hist=z['history']
    else:
        A.mkdir()
    # Original position assignments only. Never train on the L branch.
    tab=torch.load(OUT/'landing/assign.pt',weights_only=True)
    assert set(tab)==set(a)
    cache={}
    for k in a:
        r=load(k)
        y,t=tab[k]
        fg=y[0]>0
        u={key:v[fg] for key,v in inputs(r).items()}
        cache[k]=dict(**u,c=y[0,fg],target=t[fg],delta=r['delta'][fg])
    assert sum(len(x['c']) for x in cache.values())==17011
    for ep in range(first,last):
        order=a[:]
        random.Random(46+ep).shuffle(order)
        steps=[]
        for j in range(0,700,5):
            batch=[cache[s] for s in order[j:j+5]]
            z={k:torch.cat([x[k] for x in batch]) for k in batch[0]}
            idx=torch.arange(len(z['c']))
            ls=[F.smooth_l1_loss(m(z[k],z['delta'])[idx,z['c']],z['target'],beta=1/9)
                for k,m in model.items()]
            steps.append(advance(model,opt,ls,ep*140+j//5,700,.002))
        hist.append(dict(epoch=ep+1,mean=np.mean(steps,0).tolist()))
        h=checkpoint(A,model,opt,ep+1,(ep+1)*140,INPUTS,hist)
        print(hist[-1],resources(tic))
    write(A/f'fit-{last}.json',dict(sha=h,pid=os.getpid(),resources=resources(tic)))


@torch.no_grad()
def run(review):
    tic=time.monotonic()
    a,b,sc=split()
    base,co=cls_setup()
    assert INPUTS['classifier']==json.loads((OUT/'landing/sealed.json').read_bytes())['checkpoint']
    restore(SOURCE,base,co,CLS)
    m=d.Profiles(W).eval()
    model,opt=setup()
    final=A/'epoch-5.pt'
    z=restore(final,model,opt,INPUTS)
    assert z['steps']==700 and sha(final)==json.loads((A/'fit-5.json').read_bytes())['sha']
    banks={k:{} for k in ['F',*model]}
    if review:
        rec=json.loads((A/'sealed.json').read_bytes())
        assert not rec['b_labels_used']
        for k in banks:
            path=A/f'{k}.json.gz'
            assert rec['arms'][k]['sha']==sha(path)
            banks[k]=json.loads(gzip.decompress(path.read_bytes()))
            assert set(banks[k])==set(b)
    for s in (b[::100] if review else b):
        r=load(s)
        logits=base['O'].cls(r['x'])
        u=inputs(r)
        for k in banks:
            reg = r['delta'].repeat(1,13) if k=='F' else model[k](u[k],r['delta']).flatten(1)
            assert torch.isfinite(logits).all() and torch.isfinite(reg).all()
            box,score,cat=m.base.roi_heads.postprocess_detections(logits,reg,[r['proposal']],[SIZE])
            v=d.native(dict(boxes=box[0],scores=score[0],labels=cat[0]),SIZE)
            if review:
                assert v==banks[k][s]
            else:
                banks[k][s]=v
    if not review:
        receipt={k:dict(rows=sum(map(len,v.values())),sha=write(A/f'{k}.json.gz',v)) for k,v in banks.items()}
        write(A/'sealed.json',dict(arms=receipt,pid=os.getpid(),b_labels_used=False,resources=resources(tic)))
        return
    import readback
    checks=[readback.inspect(A/f'epoch-{j}.pt',j,140,INPUTS) for j in range(1,6)]
    truth={s:labels(files[index[s]]) for s in b}
    assert sum(map(len,truth.values()))==5296
    results=dict(readback=checks,seal=rec,reader=os.getpid(),inputs=INPUTS)
    hits={}
    for k,bank in banks.items():
        pred={s:[E.Box(int(c),tuple(v[:4]),v[-1]) for c,*v in bank[s]] for s in b}
        ap=E.score_competition(truth,pred)
        hits[k]=np.concatenate([match(truth[s],pred[s]) for s in b])
        cover=np.concatenate([cov(truth[s],bank[s]) for s in b],axis=1)
        results[k]=dict(map_pct=100*ap['mAP50-95'],ap_pct=[100*q for q in ap['by_iou'].values()],
                        class_pct={c:100*q['AP50-95'] for c,q in ap['per_class'].items()},
                        hit=hits[k].sum(0).tolist(),any_same=cover.sum(1).tolist())
    for k in 'FSBU':
        a,h=hits[k],hits['G']
        results['G-'+k]=dict(gain=(h&~a).sum(0).tolist(),loss=(a&~h).sum(0).tolist(),
                            net=(h.sum(0)-a.sum(0)).tolist(),delta_pp=results['G']['map_pct']-results[k]['map_pct'])
    results['resources']=resources(tic)
    write(A/'result.json',results)
    print('transfer',[(k,results[k]['map_pct']) for k in banks],resources(tic))


if __name__=='__main__':
    disk()
    if sys.argv[1]=='fit':
        fit(*map(int,sys.argv[2:]))
    else:
        run(sys.argv[1]=='review')
