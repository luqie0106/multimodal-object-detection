"""Capacity check for G. One matched shared four-output regression on 1024 RoI activations.
Zero residual, same ordinary assignments, foreground sample order, loss, optimizer, LR
and training budget as transfer.py G. Only B700, same fixed A700 classifier.
"""
import json
import sys
import gzip
from common import (torch,nn,F,np,sha,write,OUT,D,Path,files,index,labels,E,random,
                    advance,restore,checkpoint,time,resources,os)
from landing import split,load,match,cov,setup as cls_setup,INPUTS as CLS
from region import disk,d,W,SIZE
from transfer import SOURCE,INPUTS as T

A = OUT/'direct'
INPUTS = dict(source=sha(Path(__file__)),transfer=T)


def setup():
    torch.manual_seed(46)
    model=nn.ModuleDict(dict(R=nn.Linear(1024,4)))
    for p in model.parameters():
        nn.init.zeros_(p)
    return model,torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)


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
    tab=torch.load(OUT/'landing/assign.pt',weights_only=True)
    assert set(tab)==set(a)
    cache={}
    for k in a:
        r=load(k)
        y,t=tab[k]
        fg=y[0]>0
        cache[k]=dict(x=r['x'][fg],target=t[fg],delta=r['delta'][fg])
    assert sum(len(x['x']) for x in cache.values())==17011
    for ep in range(first,last):
        order=a[:]
        random.Random(46+ep).shuffle(order)
        steps=[]
        for j in range(0,700,5):
            batch=[cache[s] for s in order[j:j+5]]
            z={k:torch.cat([x[k] for x in batch]) for k in batch[0]}
            loss=F.smooth_l1_loss(model['R'](z['x'])+z['delta'],z['target'],beta=1/9)
            steps.append(advance(model,opt,[loss],ep*140+j//5,700,.002))
        hist.append(dict(epoch=ep+1,mean=np.mean(steps,0).tolist()))
        h=checkpoint(A,model,opt,ep+1,(ep+1)*140,INPUTS,hist)
        print(hist[-1],resources(tic))
    write(A/f'fit-{last}.json',dict(sha=h,pid=os.getpid(),resources=resources(tic)))


@torch.no_grad()
def run(review):
    tic=time.monotonic()
    a,b,sc=split()
    base,co=cls_setup()
    assert T['classifier']==json.loads((OUT/'landing/sealed.json').read_bytes())['checkpoint']
    restore(SOURCE,base,co,CLS)
    m=d.Profiles(W).eval()
    model,opt=setup()
    final=A/'epoch-5.pt'
    z=restore(final,model,opt,INPUTS)
    assert z['steps']==700 and sha(final)==json.loads((A/'fit-5.json').read_bytes())['sha']
    bank={}
    path=A/'R.json.gz'
    if review:
        rec=json.loads((A/'sealed.json').read_bytes())
        assert not rec['b_labels_used'] and rec['sha']==sha(path)
        bank=json.loads(gzip.decompress(path.read_bytes()))
        assert set(bank)==set(b)
    for s in (b[::100] if review else b):
        r=load(s)
        logits=base['O'].cls(r['x'])
        reg=(model['R'](r['x'])+r['delta']).repeat(1,13)
        assert torch.isfinite(logits).all() and torch.isfinite(reg).all()
        box,score,cat=m.base.roi_heads.postprocess_detections(logits,reg,[r['proposal']],[SIZE])
        v=d.native(dict(boxes=box[0],scores=score[0],labels=cat[0]),SIZE)
        if review:
            assert v==bank[s]
        else:
            bank[s]=v
    if not review:
        write(A/'sealed.json',dict(rows=sum(map(len,bank.values())),sha=write(path,bank),
                                    pid=os.getpid(),b_labels_used=False,resources=resources(tic)))
        return
    import readback
    checks=[readback.inspect(A/f'epoch-{j}.pt',j,140,INPUTS) for j in range(1,6)]
    truth={s:labels(files[index[s]]) for s in b}
    pred={s:[E.Box(int(c),tuple(v[:4]),v[-1]) for c,*v in bank[s]] for s in b}
    ap=E.score_competition(truth,pred)
    hits=np.concatenate([match(truth[s],pred[s]) for s in b])
    cover=np.concatenate([cov(truth[s],bank[s]) for s in b],axis=1)
    result=dict(map_pct=100*ap['mAP50-95'],ap_pct=[100*q for q in ap['by_iou'].values()],
                class_pct={c:100*q['AP50-95'] for c,q in ap['per_class'].items()},
                hit=hits.sum(0).tolist(),any_same=cover.sum(1).tolist())
    write(A/'result.json',dict(R=result,readback=checks,inputs=INPUTS,reader=os.getpid(),seal=rec,resources=resources(tic)))
    print('direct',result['map_pct'],resources(tic))


if __name__=='__main__':
    disk()
    if sys.argv[1]=='fit':
        fit(*map(int,sys.argv[2:]))
    else:
        run(sys.argv[1]=='review')
