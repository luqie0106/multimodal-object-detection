"""Native joint field. Same proposal encoder, same targets. No scoring code."""
import json, sys, time, os, copy, random
from pathlib import Path
from common import (torch, nn, F, np, tokens, files, index, labels, sha, advance, checkpoint,
                    restore, resources, write, publish, OUT, D as PREV)
from landing import split, setup as old_setup, A, INPUTS as OLD, d, W, SIZE, CODER, assign
from region import pairing, read, detector, E5
from torchvision.ops import box_convert,clip_boxes_to_image
from readback import inspect

ROOT=Path(__file__).resolve().parents[1]
scale=torch.tensor([1024.,576.])
axis=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
def sample(field,box):
    # B,N,4 in model pixels. Compare four points inside with four outside.
    c,h=box.split(2,dim=-1)
    center=2*c/scale-1
    grid=center[:,:,None]+(h/scale)[:,:,None]*axis
    grid=torch.cat([center[:,:,None]+a*(grid-center[:,:,None]) for a in (.55,1.3)],dim=2)
    y=F.grid_sample(field.permute(0,3,1,2),grid,padding_mode='border',align_corners=False)
    return (y[:,:,:,:4]-y[:,:,:,4:]).permute(0,2,3,1)

def box(p,delta):
    b=CODER.decode_single(delta.flatten(0,1),p.flatten(0,1))
    return box_convert(b,'xyxy','cxcywh').view_as(p)

class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.reg=nn.Linear(384,4,bias=False)
        self.cls=nn.Linear(384,13)
        nn.init.zeros_(self.reg.weight)
        nn.init.zeros_(self.cls.weight)
        nn.init.zeros_(self.cls.bias)
    def forward(self,k,tok,p,base,delta,y=None):
        x=tok.roll(16,2) if k=='S' else tok
        initial=box(p,delta)
        # Four side-specific signed responses per coordinate. Keep each direction.
        field=sample(self.reg(x),initial)
        r=delta+field.diagonal(dim1=-2,dim2=-1)
        if k=='K':
            q=initial
        else:
            q=box(p,r)
            if k=='J' and y is not None:
                q=torch.where((y>0)[...,None],q,q.detach())
            else:
                q=q.detach()
        scores=base+sample(F.linear(x,self.cls.weight),q).mean(2)+self.cls.bias
        return scores,r

def setup(arms):
    torch.manual_seed(46)
    base=Field()
    net=nn.ModuleDict({k:copy.deepcopy(base) for k in arms})
    return net,torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)

def parent(tag):
    if tag=='B':
        net,opt=old_setup()
        path=A/'epoch-10.pt'
        assert sha(path)==json.loads((A/'fit-10.json').read_bytes())['final_sha']
        restore(path,net,opt,OLD)
        return net['O'].requires_grad_(False)
    return detector().head

@torch.no_grad()
def inputs(tag,keys,train):
    head=parent(tag)
    ix=pairing()
    keys=set(keys)
    cache={}
    for lo in range(0 if train or tag=='B' else 1400,1400 if train or tag=='B' else 2000,20):
        for j,x in enumerate(tokens(lo)):
            s=files[lo+j].stem
            if s not in keys:continue
            z=read(lo+j,ix)
            assert z['proposal'].shape==(256,4)
            r=z['delta']
            if tag=='B':r=r+head.reg(z['x'])
            row=dict(tok=F.layer_norm(x,(384,)),p=z['proposal'],base=head.cls(z['x']),delta=r)
            if train:
                y,t,_=assign(z)
                row.update(y=y[0],target=t)
            cache[s]=row
    assert set(cache)==keys
    return cache

def config(tag,arms):
    return dict(arms=arms,domain=tag,source=sha(Path(__file__)),seed=46,donor=d.DONOR,
                parent=sha(A/'epoch-10.pt' if tag=='B' else E5),
                epochs=5,batch=5 if tag=='B' else 10,steps=700,peak=.002,warmup=35,
                schedule='cosine .55+.45*cos(pi*step/700)',sampler='sorted, Random(46+completed_epochs)',
                dependencies={k:sha(PREV/'src'/k) for k in ['common.py','landing.py','region.py','extract.py']})

def fit(out,tag,arms,first,last):
    tic=time.monotonic()
    cfg=config(tag,arms)
    net,opt=setup(arms)
    hist=[]
    if first:
        z=restore(out/f'epoch-{first}.pt',net,opt,cfg)
        hist=z['history']
        assert z['steps']==140*first
    else:
        out.mkdir()
    order=split()[0] if tag=='B' else sorted(a.stem for a in files[:1400])
    cache=inputs(tag,order,True)
    print('cache',len(cache),resources(tic))
    bs=cfg['batch']
    for ep in range(first,last):
        ids=order[:]
        random.Random(46+ep).shuffle(ids)
        logs=[]
        gradients=[]
        for j in range(0,len(ids),bs):
            rows=[cache[s] for s in ids[j:j+bs]]
            b={k:torch.stack([x[k] for x in rows]) for k in rows[0]}
            target=b.pop('target')
            fg=b['y']>0
            losses=[]
            for k,m in net.items():
                logits,r=m(k,**b)
                ce=F.cross_entropy(logits.flatten(0,1),b['y'].flatten())
                loc=F.smooth_l1_loss(r[fg],target[fg],beta=1/9)
                if k=='J' and j//bs in (1,35,70,105):
                    gc,gl=[torch.autograd.grad(t,m.reg.weight,retain_graph=True)[0].flatten() for t in (ce,loc)]
                    gradients.append([float(gc.norm()),float(gl.norm()),float(F.cosine_similarity(gc,gl,dim=0))])
                losses.append(ce+loc)
            logs.append(advance(net,opt,losses,140*ep+j//bs,700,.002))
        hist.append(dict(epoch=ep+1,mean=np.mean(logs,0).tolist(),gradient=gradients))
        h=checkpoint(out,net,opt,ep+1,140*(ep+1),cfg,hist)
        print(hist[-1],resources(tic))
    write(out/f'fit-{last}.json',dict(inputs=cfg,final_sha=h,history=hist,pid=os.getpid(),resources=resources(tic)))

@torch.no_grad()
def export(out,tag,arms):
    tic=time.monotonic()
    cfg=config(tag,arms)
    net,opt=setup(arms)
    path=out/'epoch-5.pt'
    restore(path,net,opt,cfg)
    checks=[inspect(out/f'epoch-{i}.pt',i,140,cfg) for i in range(1,6)]
    assert checks[-1]['sha']==json.loads((out/'fit-5.json').read_bytes())['final_sha']
    names=split()[1] if tag=='B' else [p.stem for p in files[1400:]]
    cache=inputs(tag,names,False)
    m=d.Profiles(W).eval()
    roi=m.base.roi_heads
    banks={k:{} for k in 'F'+arms}
    (out/'pre').mkdir()
    for s in names:
        data=cache.pop(s)
        p=data['p']
        raw={'F':(data['base'],data['delta'],p)}
        for k,model in net.items():
            a,r=model(k,**{v:t[None] for v,t in data.items()})
            raw[k]=(a[0],r[0],p)
        for k,(a,r,p) in raw.items():
            assert torch.isfinite(a).all() and torch.isfinite(r).all()
            bb,ss,cc=roi.postprocess_detections(a,r.repeat(1,13),[p],[SIZE])
            banks[k][s]=d.native(dict(boxes=bb[0],scores=ss[0],labels=cc[0]),SIZE)
        torch.save(raw,out/'pre'/(s+'.pt'))
    write(out/'readback.json',dict(checks=checks,reader=os.getpid()))
    if tag=='H':
        publish(out,banks,path,tic)
    else:
        rec={k:dict(sha256=write(out/(k+'.json.gz'),bank),rows=sum(map(len,bank.values()))) for k,bank in banks.items()}
        write(out/'sealed.json',dict(arms=rec,images=len(names),labels_read=False,
              checkpoint=sha(path),resources=resources(tic)))
    print('COMPLETE',resources(tic))

if __name__=='__main__':
    tag,arms,mode=sys.argv[1:4]
    assert tag in ('B','H') and set(arms)<=set('JDKS')
    out=ROOT/'out'/tag
    if mode=='fit':fit(out,tag,arms,*map(int,sys.argv[4:]))
    elif mode=='export':export(out,tag,arms)
