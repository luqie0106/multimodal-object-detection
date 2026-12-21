"""CPU screening detector. One center network with three matched size readouts."""
from points import HERE,train,val,labels,np,sys,json,gzip,time,resource
from encode import H,W
import copy,random,math
import torch
from torch import nn
from torch.nn import functional as F

names=['mask','shift','real']
grid=torch.tensor([2*W,2*H],dtype=torch.float32)

def chunks(start,stop):
    files=train+val
    for lo in range(start,stop,20):
        with np.load(HERE/f'patch-{lo}.npz') as a:
            assert a['stems'].tolist()==[p.stem for p in files[lo:lo+20]]
            yield torch.from_numpy(a['x']).float(),torch.from_numpy(a['d']),files[lo:lo+20]


def target(files):
    positives=[]
    heat=torch.zeros(len(files),2*H,2*W,12)
    for i,p in enumerate(files):
        for b in labels(p):
            xywh=torch.tensor(b.xywh).view(2,2)*grid
            xy,wh=xywh
            x,y=xy.long().tolist()
            x,y=min(x,2*W-1),min(y,2*H-1)
            heat[i,y,x,b.category]=1
            positives.append([i,y,x,b.category,*(xy-torch.tensor([x+.5,y+.5])).tolist(),*torch.log(wh/4).tolist()])
    return heat,torch.tensor(positives)


class Points(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(384,96),nn.LayerNorm(96),nn.GELU())
        self.context=nn.Sequential(nn.Conv2d(96,128,3,padding=1),nn.GroupNorm(8,128),nn.GELU(),
                                   nn.Conv2d(128,4*64,1),nn.PixelShuffle(2))
        self.cls=nn.Linear(64,12)
        nn.init.constant_(self.cls.bias,-4)
        self.offset=nn.Linear(64,2)
        self.cls_size=nn.Linear(64,2)
        self.towers=nn.ModuleList([nn.Sequential(nn.Linear(64+12+18,96),nn.LayerNorm(96),
                                  nn.GELU(),nn.Linear(96,2))])
        for _ in range(2):
            self.towers.append(copy.deepcopy(self.towers[0]))

    def forward(self,x):
        v=self.project(F.layer_norm(x,(384,)))
        z=self.context(v.permute(0,3,1,2)).permute(0,2,3,1)
        return z,self.cls(z)

    def sizes(self,z,d,idx):
        i,y,x,c=idx
        # Read the same RGB features and same local support for all three heads.
        v=z[i,y,x].detach()
        a,b=torch.meshgrid(torch.arange(-1,2),torch.arange(-1,2),indexing='ij')
        r=(y[:,None]+a.flatten()).clamp(0,2*H-1)
        s=(x[:,None]+b.flatten()).clamp(0,2*W-1)
        local=d[i[:,None],r,s]
        m=local[:,:,0]
        true=local[:,:,1]*m
        remote=d[i[:,None],r,(s+W)%(2*W)]
        shift=remote[:,:,1]*remote[:,:,0]*m
        base=torch.cat([v,2*F.one_hot(c,12),m],1)
        return torch.stack([head(torch.cat([base,u],1)) for head,u in
                            zip(self.towers,[torch.zeros_like(m),shift,true])])

    def losses(self,x,d,truth):
        z,logits=self(x)
        h,t=truth
        i,y,x,c=t[:,:4].long().T
        pos=z[i,y,x]
        p=logits.sigmoid()
        focal=(F.softplus(logits)*(1-h)*p.square()+F.softplus(-logits)*h*(1-p).square()).sum()/len(t)
        xy=F.smooth_l1_loss(self.offset(pos),t[:,4:6],beta=.1)
        wh=F.smooth_l1_loss(self.cls_size(pos),t[:,6:8],beta=.1)
        pred=self.sizes(z,d,(i,y,x,c))
        reg=F.smooth_l1_loss(pred,t[None,:,6:8].expand_as(pred),beta=.1,reduction='none').mean((1,2))
        return torch.cat([torch.stack([focal,xy,wh]),reg])

    @torch.no_grad()
    def detect(self,x,d):
        z,logits=self(x)
        p=logits.permute(0,3,1,2).sigmoid()
        peak=p*(p==F.max_pool2d(p,3,1,1))
        sc,j=peak.flatten(1).topk(300)
        i=torch.arange(len(x))[:,None].expand_as(j).flatten()
        j=j.flatten()
        c=j//(4*W*H)
        y=(j//(2*W))%(2*H)
        x=j%(2*W)
        xy=(torch.stack([x,y],1)+.5+self.offset(z[i,y,x]))/grid
        wh=self.sizes(z,d,(i,y,x,c)).exp()*4/grid
        assert torch.isfinite(wh).all() and torch.isfinite(xy).all() and torch.isfinite(sc).all()
        # Preserve identical centers and ranks. Drop out-of-view centers in every arm.
        valid=(xy>=0).all(1)&(xy<=1).all(1)&(sc.flatten()>=.001)
        out={}
        for name,r in zip(names,wh):
            rows=torch.cat([c[:,None],xy,r.clamp(max=1),sc.reshape(-1,1)],1)
            out[name]=[a[v].tolist() for a,v in zip(rows.reshape(-1,300,6),valid.reshape(-1,300))]
        return out


def run(smoke):
    torch.manual_seed(46)
    torch.set_num_threads(1)
    net=Points()
    common=[p for n,p in net.named_parameters() if not n.startswith('towers.')]
    groups=[common]+[list(m.parameters()) for m in net.towers]
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    order=list(range(0,1400,20))
    epochs=12
    start=time.monotonic()
    updates=0
    log=[]
    for epoch in range(epochs):
        random.Random(46+epoch).shuffle(order)
        losses=[]
        for lo in ([0] if smoke else order):
            x,d,files=next(chunks(lo,lo+20))
            if updates==0:
                before=[p[-2].detach().clone() for p in groups]
            lr=.002*min(1,(updates+1)/35)*(.1+.9*(1+math.cos(math.pi*updates/(epochs*70)))/2)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            ls=net.losses(x,d,target(files))
            assert torch.isfinite(ls).all()
            ls.sum().backward()
            for g in groups:
                nn.utils.clip_grad_norm_(g,5.,error_if_nonfinite=True)
            opt.step()
            if updates==0:
                update=[(p[-2].detach()-b).norm().item() for p,b in zip(groups,before)]
                print('first',update)
                assert min(update)>0
            updates+=1
            losses.append(ls.detach().numpy())
        row=[updates,round(time.monotonic()-start,2),np.mean(losses,axis=0).round(6).tolist()]
        print(row)
        log.append(row)
        if smoke:
            print('detections',len(net.eval().detect(x[:2],d[:2])['real'][0]))
            return
    assert updates==840
    ck=HERE/'dense-final.pt'
    torch.save(net.state_dict(),ck)
    final=Points()
    final.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
    final.eval()
    out={k:{} for k in names}
    for x,d,files in chunks(1400,2000):
        for k,rows in final.detect(x,d).items():
            out[k].update({p.stem:a for p,a in zip(files,rows,strict=True)})
    with gzip.open(HERE/'predictions.json.gz','wt',compresslevel=2) as fp:
        json.dump(out,fp,allow_nan=False,separators=(',',':'))
    summary=dict(epochs=log,first_update=update,wall_s=time.monotonic()-start,cpu_s=time.process_time(),
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (HERE/'fit.json').write_text(json.dumps(summary,indent=1)+'\n')
    print('done',summary['wall_s'],summary['peak_kib'])

if __name__=='__main__':
    run(sys.argv[1]=='smoke')
