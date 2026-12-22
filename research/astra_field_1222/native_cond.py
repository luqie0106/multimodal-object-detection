"""H600 evaluation of blind conditional detectors. Reuse existing F and official E05."""
import time,json
from common import write,torch,np,OUT,resources,E
from measure import ROOT,stages,count,TH
from parts_score import lineage
from box_score import read,ground,S,stats,contrast,beat,reports
from audit import load_ledger
from region import read as feature,pairing
from common import index

def main():
    tic=time.monotonic()
    folder=ROOT/'out/conditionalH'
    _,banks=read(folder)
    old=OUT/'regions'
    dest=folder/'single'
    dest.mkdir(exist_ok=True)
    hashes={}
    for k,bank in banks.items():
        path=dest/(k+'.json.gz')
        out={s:[[v.category,*v.xywh,v.confidence] for v in E.top_predictions(
            [E.Box(int(c),tuple(b[:4]),b[4]) for c,*b in q])] for s,q in bank.items()}
        if not path.exists():hashes[k]=S.emit(path,out)
        else:
            assert S.gz(path)==out
            hashes[k]=S.sha(path)
    scores,stems=reports(np,E,dest,list(hashes),lambda k:S.pin(dest/(k+'.json.gz'),hashes[k]))
    BA,names,g,w,n,novel=ground(np,E)
    assert names==stems
    scores['F']=dict(np.load(old/'pool/single-F.npz'))
    assert scores['F']['stems'].tolist()==list(stems)
    ledger=load_ledger(stems,g)
    new=np.array([r['s'] in novel for r in ledger])[:,None]
    subsets={'all':np.ones((len(ledger),len(TH)),bool),'novel':new}
    for pool in S.P:
        a=np.array([r[pool]['any'] for r in ledger])[:,None]>=TH
        c=np.array([r[pool]['same'] for r in ledger])[:,None]>=TH
        subsets[pool+'-strict']=~a
        subsets[pool+'-wrong']=a&~c
    res=dict(images=len(names),novel_images=len(novel),gt=len(ledger),thresholds=TH.tolist(),
             scores={k:stats(v) for k,v in scores.items()},stages={},pairs={})
    layers={k:[] for k in banks}
    for s in names:
        if not g[s]:continue
        raw=torch.load(folder/'pre'/(s+'.pt'),weights_only=True)
        for k,bank in banks.items():
            a=lineage(g[s],bank[s],raw[k])
            layers[k].append(a)
    data={}
    for k,parts in layers.items():
        z=data[k]={j:np.concatenate([v[j] for v in parts]) for j in parts[0]}
        assert np.array_equal(z['tp'],scores[k]['winners']>=0)
        z['lost_floor']=z['decoded_same']&~z['floor_same']
        z['lost_publication']=z['floor_same']&~z['published_same']
        res['stages'][k]={group:{j:count(v&m) for j,v in z.items()} for group,m in subsets.items()}
    for k,b in [('N','F'),('Q','F'),('N','Q')]:
        v=contrast(np,scores[b],scores[k])
        gain=data[k]['tp']&(scores[b]['winners']<0)
        loss=~data[k]['tp']&(scores[b]['winners']>=0)
        v['novel_gains']=count(gain&new)
        v['novel_losses']=count(loss&new)
        v['novel_low_mode']=count(gain&new&data[k]['low_correct_mode'])
        v['winner_on_gain']={j:count(gain&q) for j,q in data[k].items()}
        v['winner_on_strict_gain']={j:count(gain&q&subsets['P2E2-strict']) for j,q in data[k].items()}
        res['pairs'][k+'-'+b]=v
    res['resources']=resources(tic)
    write(dest/'diagnostic.json',res)
    print('COMPLETE',[(k,v['pct'][0],v['novel_pct'][0]) for k,v in res['scores'].items()],resources(tic))
if __name__=='__main__':main()
