"""Learn to predict the same object from different patches or the same patch."""
import copy
import subprocess
from common import (D, OUT, FST, files, tokens, labels, E, nms, sha, advance, publish,
                    checkpoint, restore, resources, write, os, time, sys, random,
                    torch, nn, F, np, Path)

A = OUT/'vote'
OFFSETS = [(0, 0), (0, -2), (0, 2), (-2, 0), (2, 0)]
GRID = torch.tensor([64., 36.])
yy, xx = torch.meshgrid(torch.arange(36), torch.arange(64), indexing='ij')
VALID = torch.stack([((yy-dy>=0)&(yy-dy<36)&(xx-dx>=0)&(xx-dx<64))
                     for dy, dx in OFFSETS]).float().view(1, 5, 36, 64, 1)
INPUTS = {'cache': sha(FST/'source-seal.json'), 'source': sha(Path(__file__)),
          'common': sha(D/'src/common.py'), 'batch': 20, 'epochs': 12}


def target(lo):
    heat = torch.zeros(20,36,64,12)
    coords = []
    for i,p in enumerate(files[lo:lo+20]):
        for b in labels(p):
            xy, wh = torch.tensor(b.xywh).reshape(2,2)*GRID
            x,y = torch.minimum(xy,GRID-1e-4).long().tolist()
            heat[i,y,x,b.category] = 1
            coords.append([i,y,x, *(xy-torch.tensor([x+.5,y+.5])).tolist(), *torch.log(wh/4).tolist()])
    return heat, torch.tensor(coords)


class Voter(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(384,96), nn.LayerNorm(96), nn.GELU())
        self.mix = nn.Sequential(nn.Conv2d(96,128,3,padding=1),nn.GroupNorm(8,128),nn.GELU(),
                                 nn.Conv2d(128,4*64,1),nn.PixelShuffle(2))
        self.read = nn.Linear(64,5*16)
        with torch.no_grad():
            self.read.bias.view(5,16)[:,:12].fill_(-4)

    def forward(self,x,move):
        v = self.project(F.layer_norm(x,(384,)))
        z = self.mix(v.permute(0,3,1,2)).permute(0,2,3,1)
        out = self.read(z).view(len(x),36,64,5,16).permute(0,3,1,2,4)
        if move:
            out = torch.stack([out[:,j].roll((dy,dx),(1,2))
                               for j,(dy,dx) in enumerate(OFFSETS)],1)
        return out

    def loss(self,x,t,move):
        heat, truth = t
        votes = self(x,move)
        logits = votes[...,:12]
        p = logits.sigmoid()
        focal = F.softplus(logits)*(1-heat[:,None])*p.square()+F.softplus(-logits)*heat[:,None]*(1-p).square()
        i,y,x = truth[:,:3].long().T
        valid = VALID[0,:,y,x,0].T
        diff = votes[i,:,y,x,12:]-truth[:,None,3:]
        reg = F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.1,reduction='none').sum(-1)
        return ((focal*VALID).sum()+.5*(reg*valid).sum())/valid.sum()

    @torch.no_grad()
    def detect(self,x,move):
        z = (self(x,move)*VALID).sum(1)/VALID.sum(1)
        assert torch.isfinite(z).all()
        p = z[...,:12].permute(0,3,1,2).sigmoid()
        sc,j = (p*(p==F.max_pool2d(p,3,1,1))).flatten(1).topk(300)
        c = j//(64*36)
        y,x = (j//64)%36,j%64
        r = z[torch.arange(len(z))[:,None],y,x,12:]
        xy = (torch.stack([x,y],-1)+.5+r[...,:2])/GRID
        wh = r[...,2:].exp()*4/GRID
        assert torch.isfinite(wh).all()
        rows = torch.cat([c[...,None],xy,wh.clamp(max=1),sc[...,None]],-1)
        result = []
        for batch in rows.tolist():
            boxes = [E.Box(int(c),tuple(b[:4]),b[4]) for c,*b in batch
                     if b[4]>=.001 and 0<=b[0]<=1 and 0<=b[1]<=1]
            result.append([[b.category,*b.xywh,b.confidence] for b in nms(boxes,.70)])
        return result


def setup():
    torch.manual_seed(46)
    base = Voter()
    model = nn.ModuleDict({'O':base,'V':copy.deepcopy(base)})
    return model, torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)


def fit(first, end):
    tic = time.monotonic()
    models, opt = setup()
    history = []
    if first:
        z = restore(A/f'epoch-{first}.pt',models,opt,INPUTS)
        assert z['steps']==70*first
        history = z['history']
    else:
        A.mkdir()
    truth = {lo:target(lo) for lo in range(0,1400,20)}
    assert sum(len(t) for h,t in truth.values())==10389
    for ep in range(first,end):
        order = list(truth)
        random.Random(46+ep).shuffle(order)
        stats = []
        for i,lo in enumerate(order):
            x = tokens(lo)
            losses = [m.loss(x,truth[lo],k=='V') for k,m in models.items()]
            stats.append(advance(models,opt,losses,70*ep+i,840,.002))
        history.append(dict(epoch=ep+1, mean=np.mean(stats,0).tolist()))
        h = checkpoint(A,models,opt,ep+1,(ep+1)*70,INPUTS,history)
        print(ep+1,history[-1],h,resources(tic))
    write(A/f'fit-{end}.json',dict(inputs=INPUTS, history=history, final_sha=h,
                                   pid=os.getpid(), resources=resources(tic)))


def export():
    tic = time.monotonic()
    models,opt = setup()
    path = A/'epoch-12.pt'
    z = restore(path, models, opt, INPUTS)
    assert z['steps']==840
    models.eval()
    banks = {k:{} for k in models}
    for lo in range(1400,2000,20):
        x = tokens(lo)
        for k,m in models.items():
            banks[k].update(zip([p.stem for p in files[lo:lo+20]],m.detect(x,k=='V'),strict=True))
    publish(A,banks,path,tic)


if __name__=='__main__':
    if sys.argv[1]=='run':
        for args in [('fit','0','1'), ('fit','1','12'), ('export',)]:
            subprocess.run([sys.executable,'-Bu',__file__,*args],check=True)
    elif sys.argv[1]=='fit':
        fit(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='export':
        export()
