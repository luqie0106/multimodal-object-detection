"""Learn what portion of the original background describes a full object."""
import json,sys,random,time,os
from pathlib import Path
from common import torch,nn,F,np,sha,write,files,labels,index,advance,restore,checkpoint,resources
from landing import split,load,Head,box_iou,box_convert,clip_boxes_to_image,SIZE,CODER,d,W,INPUTS,A,setup as parent_setup
from parts import assign,Relation
from readback import inspect
from region import detector, E5, read, pairing
O=Path(__file__).resolve().parents[1]/'out/conditionalH'
cfg=dict(source=sha(Path(__file__)),assignment=sha(Path(__file__).with_name('parts.py')),
         parent=sha(E5),base=INPUTS,epochs=10,batch=20,steps=700,
         peak=.0005,warmup=35,cosine_end=.1,epoch_seed=46,arms='NQ')

def setup():
    torch.manual_seed(46)
    base=Head()
    net=nn.ModuleDict({k:Relation(base,2) for k in 'NQ'})
    return net,torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01)

def cache_data():
    ids=sorted(p.stem for p in files[:1400])
    cache={}
    ix=pairing()
    for s in ids:
        row=read(index[s],ix)
        y,t,rel,stats=assign(row)
        g=labels(files[index[s]])
        b=clip_boxes_to_image(box_convert(torch.tensor([v.xywh for v in g])*torch.tensor([1024.,576.]*2),
                                        'cxcywh','xyxy'),SIZE)
        p=row['proposal']
        valid=box_iou(p,b).max(0).values<.5
        extra=rel>0
        target=CODER.decode_single(t[extra],p[extra])
        overlap,idx=box_iou(target,b).max(1)
        assert (overlap>.999).all()
        n=torch.zeros_like(y)
        n[extra]=y[extra]*valid[idx]
        bg=extra|(y==0)
        cache[s]=[row['x'][bg],row['delta'][bg],t[bg],(rel[bg]-1).clamp(min=0),y[bg],n[bg]]
    r,a,n=[torch.cat([v[j] for v in cache.values()]) for j in (3,4,5)]
    q=torch.zeros_like(n)
    gen=torch.Generator().manual_seed(46)
    for c in range(1,13):
        for mode in (0,1):
            pool=torch.where((a==c)&(r==mode))[0]
            pick=pool[torch.randperm(len(pool),generator=gen)[:((n==c)&(r==mode)).sum()]]
            q[pick]=c
    assert torch.equal(n.bincount(minlength=13),q.bincount(minlength=13))
    for v in cache.values():
        v.append(q[:len(v[0])])
        q=q[len(v[0]):]
    return cache,dict(background=len(a),all_counts=a.bincount(minlength=13).tolist(),
        missing_counts=n.bincount(minlength=13).tolist(),overlap=sum(int(((v[-1]>0)&(v[-2]>0)).sum()) for v in cache.values()))

def fit(first,last):
    tic=time.monotonic()
    ids=sorted(p.stem for p in files[:1400])
    net,opt=setup()
    hist=[]
    if first:
        z=restore(O/f'epoch-{first}.pt',net,opt,cfg)
        assert z['steps']==70*first
        hist=z['history']
    else:O.mkdir()
    cache,audit=cache_data()
    if not first:write(O/'targets.json',audit)
    for ep in range(first,last):
        order=ids[:]
        random.Random(46+ep).shuffle(order)
        logs=[]
        for j in range(0,len(order),20):
            x,delta,t,r,*targets=[torch.cat(z) for z in zip(*(cache[s] for s in order[j:j+20]))]
            losses=[]
            for m,y in zip(net.values(),targets[1:]):
                pos=y>0
                label=torch.where(pos,2*(y-1)+1+r,0)
                cls=F.cross_entropy(m.cls(x),label)
                reg=m.reg(x[pos]).reshape(-1,2,4)
                loc=delta[pos]+reg[torch.arange(len(reg)),r[pos]]
                # Empty foreground batches still train the conditional background classifier.
                loss=F.smooth_l1_loss(loc,t[pos],beta=1/9,reduction='sum')/max(1,loc.numel())
                losses.append(cls+loss)
            logs.append(advance(net,opt,losses,70*ep+j//20,700,.0005))
        hist.append(dict(epoch=ep+1,mean=np.mean(logs,0).tolist()))
        h=checkpoint(O,net,opt,ep+1,(ep+1)*70,cfg,hist)
        print(hist[-1],resources(tic))
    write(O/f'fit-{last}.json',dict(sha=h,inputs=cfg,history=hist,pid=os.getpid(),resources=resources(tic)))

@torch.no_grad()
def export():
    tic=time.monotonic()
    net,opt=setup()
    last=O/'epoch-10.pt'
    restore(last,net,opt,cfg)
    assert sha(last)==json.loads((O/'fit-10.json').read_bytes())['sha']
    checks=[inspect(O/f'epoch-{i}.pt',i,70,cfg) for i in range(1,11)]
    model=detector()
    ix=pairing()
    roi=model.base.roi_heads
    banks={k:{} for k in net}
    (O/'pre').mkdir()
    for file in files[1400:]:
        s=file.stem
        row=read(index[s],ix)
        p,x,delta=[row[k] for k in ('proposal','x','delta')]
        records={}
        lp=model.head.cls(x).log_softmax(1)
        current=delta
        for k,m in net.items():
            conditional=lp[:,:1]+m.cls(x).log_softmax(1)
            joint=torch.cat([lp[:,1:,None],conditional[:,1:].reshape(-1,12,2)],2)
            a=torch.cat([conditional[:,:1],joint.logsumexp(2)],1)
            mode=joint.argmax(2)
            regs=torch.cat([current[:,None],delta[:,None]+m.reg(x).reshape(-1,2,4)],1)
            r=torch.cat([delta[:,None],regs.gather(1,mode[:,:,None].expand(-1,-1,4))],1).flatten(1)
            assert torch.isfinite(a).all() and torch.isfinite(r).all()
            b,scores,c=roi.postprocess_detections(a,r,[p],[SIZE])
            banks[k][s]=d.native(dict(boxes=b[0],scores=scores[0],labels=c[0]),SIZE)
            records[k]=(a,r,p,mode)
        torch.save(records,O/'pre'/(s+'.pt'))
    rec={k:dict(sha256=write(O/(k+'.json.gz'),v),rows=sum(map(len,v.values()))) for k,v in banks.items()}
    write(O/'sealed.json',dict(arms=rec,images=600,checkpoint=sha(last),labels_read=False,
        checks=checks,resources=resources(tic)))
    print('COMPLETE',resources(tic))
if __name__=='__main__':
    if sys.argv[1]=='fit':fit(*map(int,sys.argv[2:]))
    else:export()
