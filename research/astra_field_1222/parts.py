"""Predict object class and fragment-to-whole relation together."""
import json,sys,random,time,os,math
from pathlib import Path
from common import torch,nn,F,np,sha,write,files,labels,index,advance,restore,checkpoint,resources
from landing import split,load,Head,box_iou,box_convert,clip_boxes_to_image,SIZE,CODER,d,W,INPUTS,A
from readback import inspect
O=Path(__file__).resolve().parents[1]/'out/parts'
cfg=dict(source=sha(Path(__file__)),base=INPUTS,epochs=10,batch=10,steps=700,
         peak=.0005,warmup=35,cosine_end=.1,epoch_seed=46,arms='UTZ')

def assign(row):
    g=labels(files[index[row['key']]])
    p=row['proposal']
    b=clip_boxes_to_image(box_convert(torch.tensor([v.xywh for v in g])*torch.tensor([1024.,576.]*2),
                                    'cxcywh','xyxy'),SIZE)
    cat=torch.tensor([v.category+1 for v in g])
    iou=box_iou(p,b)
    ap=(p[:,2:]-p[:,:2]).prod(1)[:,None]
    ag=(b[:,2:]-b[:,:2]).prod(1)
    inter=(torch.minimum(p[:,None,2:],b[:,2:])-torch.maximum(p[:,None,:2],b[:,:2])).clamp(min=0).prod(2)
    best,owner=iou.max(1)
    good=(iou>=.15)&(inter>=.85*torch.minimum(ap,ag))
    extra=(best<.5)&(good.sum(1)==1)
    owner[extra]=good.long().argmax(1)[extra]
    rel=extra.long()*(1+(ap.flatten()>ag[owner]).long())
    y=cat[owner]*((best>=.5)|extra)
    t=CODER.encode_single(b[owner],p)
    represented=torch.zeros(len(g),dtype=torch.bool)
    represented[owner[best>=.5]]=True
    more=represented.clone()
    more[owner[extra]]=True
    return y,t,rel,torch.tensor([len(g),represented.sum(),more.sum()])

class Relation(nn.Module):
    def __init__(self,base,m):
        super().__init__()
        self.m=m
        self.cls=nn.Linear(1024,1+12*m)
        self.reg=nn.Linear(1024,4*m)
        with torch.no_grad():
            for v,u in zip(self.cls.parameters(),base.cls.parameters()):
                v[0].copy_(u[0])
                v[1:].copy_(u[1:].repeat_interleave(m,dim=0))
            self.cls.bias[1:]-=math.log(m)
            self.reg.weight.zero_()
            self.reg.bias.zero_()
    def loss(self,x,delta,y,t,rel):
        pos=y>0
        rr=rel if self.m>1 else torch.zeros_like(rel)
        logits=self.cls(x)
        lbl=torch.where(pos,(y-1)*self.m+1+rr,0)
        reg=self.reg(x[pos]).reshape(-1,self.m,4)
        r=delta[pos]+reg[torch.arange(len(reg)),rr[pos]]
        return F.cross_entropy(logits,lbl)+F.smooth_l1_loss(r,t[pos],beta=1/9)
    def decode(self,x,delta):
        z=self.cls(x)
        joint=z[:,1:].reshape(-1,12,self.m)
        a=torch.cat([z[:,:1],joint.logsumexp(2)],1)
        modes=joint.argmax(2)
        r=delta[:,None,:]+self.reg(x).reshape(-1,self.m,4)
        loc=r.gather(1,modes[:,:,None].expand(-1,-1,4))
        return a,torch.cat([delta[:,None],loc],1).flatten(1),modes

def setup():
    torch.manual_seed(46)
    base=Head()
    net=nn.ModuleDict({k:Relation(base,1 if k=='U' else 3) for k in 'UTZ'})
    return net,torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01)

def fit(first,last):
    tic=time.monotonic()
    ids=split()[0]
    net,opt=setup()
    hist=[]
    if first:
        z=restore(O/f'epoch-{first}.pt',net,opt,cfg)
        assert z['steps']==70*first
        hist=z['history']
    else:O.mkdir()
    cache={}
    audit=torch.zeros(3,dtype=torch.long)
    for s in ids:
        row=load(s)
        y,t,rel,stats=assign(row)
        audit+=stats
        cache[s]=[row['x'],row['delta'],y,t,rel]
    all_rel=torch.cat([v[-1][v[2]>0] for v in cache.values()])
    z=all_rel[torch.randperm(len(all_rel),generator=torch.Generator().manual_seed(46))]
    for v in cache.values():
        r=torch.zeros_like(v[-1])
        m=v[2]>0
        r[m]=z[:m.sum()]
        z=z[m.sum():]
        v.append(r)
    assert len(z)==0 and (all_rel==0).sum()==17011
    if not first:
        write(O/'targets.json',dict(gt_old_new=audit.tolist(),counts=all_rel.bincount().tolist()))
    for ep in range(first,last):
        order=ids[:]
        random.Random(46+ep).shuffle(order)
        logs=[]
        for j in range(0,len(order),10):
            x,delta,y,t,r,q=[torch.cat(z) for z in zip(*(cache[s] for s in order[j:j+10]))]
            losses=[m.loss(x,delta,y,t,q if k=='Z' else r) for k,m in net.items()]
            logs.append(advance(net,opt,losses,70*ep+j//10,700,.0005))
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
    model=d.Profiles(W).eval()
    roi=model.base.roi_heads
    banks={k:{} for k in net}
    (O/'pre').mkdir()
    for s in split()[1]:
        row=load(s)
        p=row['proposal']
        records={}
        for k,m in net.items():
            a,r,mode=m.decode(row['x'],row['delta'])
            assert torch.isfinite(a).all() and torch.isfinite(r).all()
            b,scores,c=roi.postprocess_detections(a,r,[p],[SIZE])
            banks[k][s]=d.native(dict(boxes=b[0],scores=scores[0],labels=c[0]),SIZE)
            records[k]=(a,r,p,mode)
        torch.save(records,O/'pre'/(s+'.pt'))
    rec={k:dict(sha256=write(O/(k+'.json.gz'),v),rows=sum(map(len,v.values()))) for k,v in banks.items()}
    write(O/'sealed.json',dict(arms=rec,images=700,checkpoint=sha(last),labels_read=False,
        checks=checks,resources=resources(tic)))
    print('COMPLETE',resources(tic))
if __name__=='__main__':
    if sys.argv[1]=='fit':fit(*map(int,sys.argv[2:]))
    else:export()
