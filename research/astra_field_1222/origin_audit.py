"""How many N gains actually need new coordinates? Evidence at exactly matched winners."""
import time
from pathlib import Path
from common import E,files,labels,index,torch,np,write,resources
from landing import C,CODER,SIZE,clip_boxes_to_image,box_convert,cov,split
from box_score import read,ground,S
from measure import ROOT,count,sealed,TH
from parts_score import winners
from audit import load_ledger

def one(g,raw,base,bank,old):
    t=np.array([b.xyxy for b in g])
    scale=np.array([1024.,576.]*2)
    a,r,p,modes=raw
    pa,pr,pp=base
    assert torch.equal(p,pp)
    q=clip_boxes_to_image(CODER.decode_single(r,p).reshape(-1,13,4),SIZE)
    b=box_convert(q.double(),'xyxy','cxcywh').numpy()/scale
    x=C.iou(t,clip_boxes_to_image(CODER.decode_single(pr,p),SIZE).numpy()/scale)
    pred=a.softmax(1).numpy()
    w=winners(g,bank)
    prev=winners(g,old)>=0
    plus=(w>=0)&~prev
    switched,needed,unchanged,ambiguous=[np.zeros_like(plus) for _ in range(4)]
    for v in np.unique(w[plus]):
        c,*row=bank[v]
        c=int(c)+1
        ids=np.flatnonzero((pred[:,c]==row[-1])&(b[:,c]==row[:4]).all(1))
        assert len(ids)>0
        mask=plus&(w==v)
        if len(ids)>1:
            ambiguous|=mask
            continue
        j=ids[0]
        if modes[j,c-1]!=0:
            switched|=mask
            needed|=mask&(x[:,j,None]<TH)
        else:unchanged|=mask
    published=cov(g,old)
    return dict(gain=plus,loss=prev&(w<0),switched=switched,needed_at_winning_roi=needed,
               no_old_decode=plus&(x.max(1)[:,None]<TH),no_old_native=plus&~published[0],
               no_old_correct=plus&~published[1],unchanged_path=unchanged,ambiguous=ambiguous)

def run(tag):
    h=tag=='H'
    folder=ROOT/'out'/('conditionalH' if h else 'conditional')
    f=ROOT/'out'/tag
    if h:
        ba,names,g,w,n,novel=ground(np,E)
        led=load_ledger(names,g)
        scenes=np.array([v['sc'] for v in led])
        mask=np.array([v['s'] in novel for v in led])[:,None]
        missing=np.array([not v['P13E2']['wins'][0] for v in led])
        ref={p:np.array([v[p]['wins'] for v in led])>0 for p in S.P}
    else:
        _,names,sc=split()
        g={s:labels(files[index[s]]) for s in names}
        scenes=np.array([sc[s] for s in names for _ in g[s]])
    categories=np.array([b.category for s in names for b in g[s]])
    result={}
    baseline=sealed(f,names)['F']
    banks=sealed(folder,names)
    entries={k:[] for k in 'NQ'}
    for s in names:
        if not g[s]:continue
        z=torch.load(folder/'pre'/(s+'.pt'),weights_only=True)
        b=torch.load(f/'pre'/(s+'.pt'),weights_only=True)['F']
        for k in entries:entries[k].append(one(g[s],z[k],b,banks[k][s],baseline[s]))
    for k,rows in entries.items():
        vals={j:np.concatenate([v[j] for v in rows]) for j in rows[0]}
        assert not (vals['no_old_decode']&~vals['needed_at_winning_roi']).any()
        def agg(m):return {j:count(x&m) for j,x in vals.items()}
        d=dict(overall=agg(True),by_class={c:agg((categories==j)[:,None]) for j,c in enumerate(E.CLASSES)},
               new_geometry_scenes=[len(set(scenes[x])) for x in vals['no_old_decode'].T])
        if h:
            d.update(novel=agg(mask),both_pool_miss=agg(~ref['P13E2']&~ref['P2E2']))
        result[k]=d
    print(tag,result['N']['overall'])
    return result
if __name__=='__main__':
    tic=time.monotonic()
    res={k:run(k) for k in 'BH'}
    res['resources']=resources(tic)
    write(ROOT/'out/origin.json',res)
