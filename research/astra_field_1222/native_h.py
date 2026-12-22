"""Native E05 plus GT-wise evidence. No changes to the pool or experiment arms."""
import sys,time,json
from pathlib import Path
from common import write,sha,torch,np,OUT,resources,E
from measure import ROOT,stages,count,TH
from landing import CODER,clip_boxes_to_image,SIZE,box_convert
from parts_score import winners
from box_score import read,ground,S,stats,contrast,beat,reports
from audit import load_ledger
def link(g,bank,raw):
    a,r,p=raw
    q=clip_boxes_to_image(CODER.decode_single(r,p),SIZE)
    raw_box=box_convert(q.double(),'xyxy','cxcywh').numpy()/np.array([1024.,576.]*2)
    prob=a.softmax(1).numpy()
    win=winners(g,bank)
    supp,unknown=[np.zeros_like(win,dtype=bool) for _ in range(2)]
    for j in np.unique(win[win>=0]):
        c,*row=bank[j]
        agree=(prob[:,int(c)+1]==row[-1])&(raw_box==row[:4]).all(1)
        assert agree.any()
        if agree[:256].any() and agree[256:].any():unknown|=win==j
        elif agree[256:].any():supp|=win==j
    return supp,unknown

def main(tag):
    tic=time.monotonic()
    folder=ROOT/'out'/tag
    ir=tag=='irH'
    _,banks=read(folder)
    if ir:banks.update(read(folder/'aux')[1])
    old=OUT/'regions'
    banks['F']=read(old)[1]['F']
    dest=folder/'single'
    dest.mkdir(exist_ok=True)
    # Use the published top-100 list, preserving the official order for ties.
    hashes={}
    for k,bank in banks.items():
        if k=='F':continue
        path=dest/(k+'.json.gz')
        out={s:[[v.category,*v.xywh,v.confidence] for v in E.top_predictions(
            [E.Box(int(c),tuple(b[:4]),b[4]) for c,*b in q])] for s,q in bank.items()}
        if not path.exists():hashes[k]=S.emit(path,out)
        else:
            assert S.gz(path)==out
            hashes[k]=sha(path)
    scores,stems=reports(np,E,dest,list(hashes),lambda k:S.pin(dest/(k+'.json.gz'),hashes[k]))
    BA,names,g,w,n,novel=ground(np,E)
    assert names==stems
    scores['F']=dict(np.load(old/'pool/single-F.npz'))
    assert scores['F']['stems'].tolist()==list(stems)
    ledger=load_ledger(stems,g)
    new=np.array([r['s'] in novel for r in ledger])[:,None]
    subgroups={'all':np.ones((len(ledger),len(TH)),bool),'novel':new}
    for pool in S.P:
        a=np.array([r[pool]['any'] for r in ledger])[:,None]>=TH
        c=np.array([r[pool]['same'] for r in ledger])[:,None]>=TH
        subgroups[pool+'-strict']=~a
        subgroups[pool+'-wrong']=a&~c
    res=dict(images=len(names),novel_images=len(novel),gt=len(ledger),thresholds=TH.tolist(),
             counts={k:count(v) for k,v in subgroups.items()},scores={k:stats(v) for k,v in scores.items()})
    layers={k:[] for k in banks}
    for s in names:
        if not g[s]:continue
        raw=torch.load((folder/'pre' if ir else ROOT/'out/H/pre')/(s+'.pt'),weights_only=True)
        if ir:
            raw=raw['raw']
            raw['F']=raw['O']
        else:
            raw['Y']=(raw['K'][0],raw['F'][1],raw['F'][2])
        for k,bank in banks.items():
            v=raw[k] if k in raw else tuple(torch.cat(pair) for pair in zip(raw['O'],raw[k[1]]))
            a=stages(g[s],v,bank[s])
            a['tp']=winners(g[s],bank[s])>=0
            if ir and len(k)==2:
                a['supplement_winner'],a['ambiguous_winner']=link(g[s],bank[s],v)
            layers[k].append(a)
    res['stages']={}
    data={}
    for k,parts in layers.items():
        z=data[k]={j:np.concatenate([v[j] for v in parts]) for j in parts[0]}
        assert np.array_equal(z['tp'],scores[k]['winners']>=0)
        assert not (z['tp']&~z['native_same']).any()
        z['lost_floor_or_size']=z['decoded']&~z['correct_above_floor']
        z['lost_publication']=z['correct_above_floor']&~z['native_same']
        z['not_matched']=z['native_same']&~z['tp']
        res['stages'][k]={group:{j:count(v&m) for j,v in z.items()} for group,m in subgroups.items()}
    pairs=[(k,'F') for k in banks if k!='F']
    pairs+=([('OI','OV'),('OI','OM'),('I','V'),('I','M')] if ir else [('J','D'),('D','K'),('K','Y')])
    res['pairs']={}
    for k,b in pairs:
        v=contrast(np,scores[b],scores[k])
        gain=data[k]['tp']&~data[b]['tp']
        loss=data[b]['tp']&~data[k]['tp']
        v['novel_gains']=count(gain&new)
        v['novel_losses']=count(loss&new)
        v['gains_no_old_native_any']=count(gain&~data[b]['native_any'])
        if 'supplement_winner' in data[k]:
            actual=gain&data[k]['supplement_winner']
            v['gains_by_supplement']=count(actual)
            v['supplement_no_old_native_any']=count(actual&~data[b]['native_any'])
            v['supplement_strict']=count(actual&subgroups['P2E2-strict'])
        res['pairs'][k+'-'+b]=v
    res['resources']=resources(tic)
    write(dest/'diagnostic.json',res)
    print('COMPLETE',[(k,v['pct'][0],v['novel_pct'][0]) for k,v in res['scores'].items()],resources(tic))

if __name__=='__main__':main(sys.argv[1])
