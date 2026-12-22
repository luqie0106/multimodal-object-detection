"""Secondary Train-only experiment. Voter supervision split by task, no H600 reuse.
Decision fixed before running: D must beat O and V on B700 mAP and net AP75
matches to merit further work. Same 12 exposures (420 batch updates) in all arms.
"""
import copy
import gzip
import json
import sys
from common import (D, OUT, files, tokens, sha, advance, checkpoint, restore, resources,
                    write, os, time, random, torch, np, nn, E, Path)
import vote
from landing import split, match, cov, disk, C

A = OUT/'split'
INPUTS = dict(source=sha(Path(__file__)),voter=vote.INPUTS,
              folds={k:C.P[k][1] for k in 'ABS'},epochs=12,batch=20)


class SplitVoter(vote.Voter):
    def forward(self,x,mode):
        plain = super().forward(x,False)
        if mode=='O':
            return plain
        moved = torch.stack([plain[:,j].roll((dy,dx),(1,2))
                             for j,(dy,dx) in enumerate(vote.OFFSETS)],1)
        if mode=='V':
            return moved
        return torch.cat([plain[...,:12],moved[...,12:]],-1)


def setup():
    torch.manual_seed(46)
    init = SplitVoter()
    model = nn.ModuleDict({k:copy.deepcopy(init) for k in 'OVD'})
    return model,torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)


def materialize(names):
    selected = set(names)
    xx, paths = [],[]
    for lo in range(0,1400,20):
        x = tokens(lo)
        for j,p in enumerate(files[lo:lo+20]):
            if p.stem in selected:
                xx.append(x[j].half())
                paths.append(p)
    assert len(paths)==len(selected)==700
    return paths,xx


def fit(first,end):
    tic = time.monotonic()
    a,b,_ = split()
    paths,xx = materialize(a)
    # Reuse target builder with only the A700 filenames in its local view.
    vote.files = paths
    train = {i:vote.target(i) for i in range(0,700,20)}
    assert sum(len(t) for _,t in train.values())==5093
    model,opt = setup()
    hist = []
    if first:
        z = restore(A/f'epoch-{first}.pt',model,opt,INPUTS)
        hist=z['history']
        assert z['steps']==35*first
    else:
        A.mkdir()
    for ep in range(first,end):
        order=list(train)
        random.Random(46+ep).shuffle(order)
        steps=[]
        for j,i in enumerate(order):
            x = torch.stack(xx[i:i+20]).float()
            ls = [m.loss(x,train[i],k) for k,m in model.items()]
            steps.append(advance(model,opt,ls,35*ep+j,420,.002))
        hist.append(dict(epoch=ep+1,mean=np.mean(steps,0).tolist()))
        h = checkpoint(A,model,opt,ep+1,35*(ep+1),INPUTS,hist)
        print(hist[-1],resources(tic))
    write(A/f'fit-{end}.json',dict(sha=h,pid=os.getpid(),resources=resources(tic)))


def export(review=False):
    tic = time.monotonic()
    a,b,sc = split()
    model,opt = setup()
    path = A/'epoch-12.pt'
    state = restore(path,model,opt,INPUTS)
    assert state['steps']==420 and sha(path)==json.loads((A/'fit-12.json').read_bytes())['sha']
    paths,xx = materialize(b)
    bank = {k:{} for k in model}
    if review:
        record = json.loads((A/'sealed.json').read_bytes())
        for k in bank:
            dest = A/f'{k}.json.gz'
            assert sha(dest)==record['arms'][k]['sha']
            bank[k]=json.loads(gzip.decompress(dest.read_bytes()))
            assert set(bank[k])==set(b)
    for i in ([0,680] if review else range(0,700,20)):
        x = torch.stack(xx[i:i+20]).float()
        for k,m in model.items():
            y = m.detect(x,k)
            for p,v in zip(paths[i:i+20],y,strict=True):
                if review:
                    assert bank[k][p.stem]==v
                else:
                    bank[k][p.stem]=v
    if not review:
        arms = {k:dict(rows=sum(map(len,v.values())),sha=write(A/f'{k}.json.gz',v))
                for k,v in bank.items()}
        write(A/'sealed.json',dict(images=700,b_labels_used=False,arms=arms,resources=resources(tic)))
        print('B700 sealed',resources(tic))
        return
    import readback
    review_state = [readback.inspect(A/f'epoch-{j}.pt',j,35,INPUTS) for j in range(1,13)]
    truth = {p.stem:vote.labels(p) for p in paths}
    assert sum(map(len,truth.values()))==5296
    scenes = np.array([sc[s] for s in truth for _ in truth[s]])
    ids,ix = np.unique(scenes,return_inverse=True)
    boot = np.random.default_rng(46).multinomial(len(ids),np.full(len(ids),1/len(ids)),1000)
    results = dict(checkpoints=review_state,seal=record,reader=os.getpid(),reader_images=40,scenes=len(ids))
    wins = {}
    for k,v in bank.items():
        pred = {s:[E.Box(int(c),tuple(r[:4]),r[4]) for c,*r in v[s]] for s in truth}
        ap = E.score_competition(truth,pred)
        scores = np.concatenate([cov(truth[s],v[s]) for s in truth],axis=1)
        wins[k] = np.concatenate([match(truth[s],pred[s]) for s in truth])
        results[k] = dict(map_pct=100*ap['mAP50-95'],ap_pct=[100*q for q in ap['by_iou'].values()],
                          class_pct={c:100*q['AP50-95'] for c,q in ap['per_class'].items()},
                          hit=wins[k].sum(0).tolist(),any_same=scores.sum(1).tolist())
    for t,r in [('D','V'),('D','O'),('V','O')]:
        plus = wins[t]&~wins[r]
        minus = wins[r]&~wins[t]
        diff = np.stack([np.bincount(ix,weights=w,minlength=len(ids))
                         for w in (plus.astype(int)-minus).T],1)
        results[t+'-'+r]=dict(gained=plus.sum(0).tolist(),lost=minus.sum(0).tolist(),
                              net=diff.sum(0).tolist(),net_ci95=np.quantile(boot@diff,[.025,.975],axis=0).tolist())
    results['resources']=resources(tic)
    write(A/'result.json',results)
    print('split check',[(k,results[k]['map_pct']) for k in bank],resources(tic))


if __name__=='__main__':
    disk()
    if sys.argv[1]=='fit':
        fit(*map(int,sys.argv[2:]))
    else:
        export(sys.argv[1]=='review')
