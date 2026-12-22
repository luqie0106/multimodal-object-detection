"""Two separate interventions inside a native COCO RPN detector, before filtering."""
import json
import subprocess
from common import (ROOT, D, OUT, FST, files, index, tokens, sha, advance, publish, checkpoint,
                    restore, resources, write, os, time, sys, random, torch, nn, F, np, Path)
from extract import d, W, axes
from torchvision.ops import box_convert, clip_boxes_to_image

A = OUT/'regions'
SIZE = (576, 1024)
E5 = ROOT/'runs/research/astra-mask-vanilla-extend-prep-20261221a/formal/E5-vanilla.pth'
INPUTS = {'cache': sha(FST/'source-seal.json'), 'donor': d.DONOR, 'head': sha(E5),
          'source': sha(Path(__file__)), 'common': sha(D/'src/common.py'),
          'encoder': sha(D/'src/extract.py'), 'batch':10, 'epochs':5}
assert INPUTS['head']=='5a6a436132700fa1de68ae172c340837f0cfe94f3c7b13a8b8b1687771275540'


def disk():
    src = subprocess.check_output(['findmnt','-T',str(D),'-no','SOURCE'],text=True).strip()
    assert src=='/dev/nvme0n1p3[/MMD-Astra-Q-20261221]' and (D/'tmp').is_dir()


def detector():
    m = d.Profiles(W).eval()
    h = torch.load(E5,weights_only=True,map_location='cpu')
    assert h['n']==3500 and h['donor']==d.DONOR and h['geometry']=='unchanged_donor'
    assert h['checkpoint']=='5dbd68eec9dd39a4bf3ec5100545016cac3cf46dda3ab31eb1fef800d915a9d1'
    m.head.cls.load_state_dict(h['classifier'],strict=True)
    return m.requires_grad_(False)


def center_surround(x, proposal):
    # DINO tokens cover 32x32 pixels on the resized canvas. Sample at center and
    # eight positions on a 1.5x rectangle. Both arms use the identical grid.
    r = box_convert(proposal,'xyxy','cxcywh')
    q = torch.tensor([[0.,0.],[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]])
    xy = r[:,None,:2]+.75*r[:,None,2:]*q
    grid = 2*xy/torch.tensor([1024.,576.])-1
    f = torch.stack([x, x.roll(16,1)]).permute(0,3,1,2)
    a = F.grid_sample(f,grid.expand(2,-1,-1,-1),align_corners=False,padding_mode='border')
    return F.layer_norm((a[...,0]-a[...,1:].mean(-1)).transpose(1,2),(384,))


def expert_input(experts,i):
    # One permutation per RoI, shared across coordinates, fixed across epochs.
    dev = experts-experts.mean(1,keepdim=True)
    order = torch.rand(dev.shape[:2], generator=torch.Generator().manual_seed(46+i)).argsort(1)
    return dev, dev.gather(1,order[...,None].expand_as(dev))


def cachefile(i):
    return D/'cache'/f'{i:04}.pt'


def pairing():
    rows = axes()
    ix = {Path(a['file_name']).stem:j for j,a in enumerate(rows)}
    assert set(ix)==set(index)
    assert all((ix[k]<1400)==(j<1400) for k,j in index.items())
    return ix


def read(i,ix):
    k = files[i].stem
    z = torch.load(cachefile(ix[k]),weights_only=True,map_location='cpu')
    assert z['key']==k
    return z


@torch.no_grad()
def batch(m,lo,ix,x):
    roi = m.base.roi_heads
    data = []
    for j,feature in enumerate(x):
        i = lo+j
        assert i<1400
        z = read(i,ix)
        p = z['proposal']
        b = torch.tensor([b.xywh for b in training_labels[i]])
        gt = clip_boxes_to_image(box_convert(b*torch.tensor([1024.,576.]*2),'cxcywh','xyxy'),SIZE)
        c = torch.tensor([b.category+1 for b in training_labels[i]])
        match,l = roi.assign_targets_to_proposals([p],[gt],[c])
        y = l[0]
        assert (y>=0).all()
        fg = y>0
        reg = roi.box_coder.encode_single(gt[match[0][fg]],p[fg])
        t,s = expert_input(z['experts'],i)
        center,shifted = center_surround(feature,p)
        data.append(dict(y=y,base=m.head.cls(z['x']),CT=center,CS=shifted,
                         GT=t[fg],GS=s[fg],delta=z['delta'][fg],target=reg))
    return {k:torch.cat([row[k] for row in data]) for k in data[0]}


def prepare(wait):
    global training_labels
    from common import labels
    training_labels = [labels(p) for p in files[:1400]]
    assert sum(map(len,training_labels))==10389
    tic = time.monotonic()
    ix = pairing()
    m = detector()
    A.mkdir(exist_ok=True)
    (A/'train').mkdir(exist_ok=True)
    todo = list(range(0,1400,20))
    while todo:
        disk()
        n = len(todo)
        for lo in todo.copy():
            if not all(cachefile(ix[files[i].stem]).exists() for i in range(lo,lo+20)):
                continue
            xx = tokens(lo)
            for j in (0,10):
                path = A/'train'/f'{lo+j}.pt'
                if path.exists():
                    continue
                out = batch(m,lo+j,ix,xx[j:j+10])
                tmp = path.with_suffix('.pending')
                torch.save(out,tmp)
                tmp.rename(path)
                if (lo+j)%100==0:
                    print('prepared',lo+j, len(out['y']), len(out['target']),resources(tic))
            todo.remove(lo)
        if not wait:
            break
        if len(todo)==n:
            if time.monotonic()-tic>2000:
                raise TimeoutError(todo)
            time.sleep(12)
    print('prepared',len(todo),'remaining',resources(tic))


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        # A class-conditioned linear combination of centered expert responses
        # plus class-specific affine calibration shared with the placebo.
        self.weight = nn.Parameter(torch.zeros(13,80,4))
        self.slope = nn.Parameter(torch.zeros(13,4))
        self.intercept = nn.Parameter(torch.zeros(13,4))

    def forward(self,u,delta):
        return (torch.einsum('ned,ced->ncd',u,self.weight)
                + delta[:,None]*(1+self.slope)+self.intercept)


def setup():
    torch.manual_seed(46)
    models = nn.ModuleDict({'GT':Geometry(), 'GS':Geometry(),
                            'CT':nn.Linear(384,13),'CS':nn.Linear(384,13)})
    for v in models.parameters():
        nn.init.zeros_(v)
    opt = torch.optim.AdamW(models.parameters(),lr=.002,weight_decay=.01)
    return models,opt


def criterion(models,b):
    y = b['y']
    c = y[y>0]
    losses = []
    for k,m in models.items():
        if k.startswith('G'):
            r = m(b[k],b['delta'])[torch.arange(len(c)),c]
            losses.append(F.smooth_l1_loss(r,b['target'],beta=1/9))
        else:
            losses.append(F.cross_entropy(b['base']+m(b[k]),y))
    return losses


def fit(first,end):
    tic = time.monotonic()
    models,opt = setup()
    history = []
    if first:
        z = restore(A/f'epoch-{first}.pt',models,opt,INPUTS)
        assert z['steps']==140*first
        history = z['history']
    for ep in range(first,end):
        order = list(range(0,1400,10))
        random.Random(46+ep).shuffle(order)
        stats = []
        fg = torch.zeros(13,dtype=torch.long)
        for j,lo in enumerate(order):
            b = torch.load(A/'train'/f'{lo}.pt',weights_only=True,map_location='cpu')
            fg += b['y'].bincount(minlength=13)
            losses = criterion(models,b)
            stats.append(advance(models,opt,losses,140*ep+j,700,.002))
        history.append(dict(epoch=ep+1, mean=np.mean(stats,0).tolist(), labels=fg.tolist()))
        h = checkpoint(A,models,opt,ep+1,(ep+1)*140,INPUTS,history)
        print(ep+1,history[-1],h,resources(tic))
    write(A/f'fit-{end}.json',dict(inputs=INPUTS,history=history,final_sha=h,
                                  pid=os.getpid(),resources=resources(tic)))


@torch.no_grad()
def predict(m,models,i,z,feature):
    roi = m.base.roi_heads
    p, delta = z['proposal'],z['delta']
    base = m.head.cls(z['x'])
    t,s = expert_input(z['experts'],i)
    center,shifted = center_surround(feature,p)
    reg0 = delta.repeat(1,13)
    arms = {'F':(base,reg0),
            'GT':(base,models['GT'](t,delta).flatten(1)),
            'GS':(base,models['GS'](s,delta).flatten(1)),
            'CT':(base+models['CT'](center),reg0),
            'CS':(base+models['CS'](shifted),reg0)}
    raw = dict(key=z['key'],proposal=p,logits={},reg={})
    banks = {}
    for k,(a,r) in arms.items():
        assert torch.isfinite(a).all() and torch.isfinite(r).all()
        boxes,scores,cats = roi.postprocess_detections(a,r,[p],[SIZE])
        banks[k] = d.native(dict(boxes=boxes[0],scores=scores[0],labels=cats[0]),SIZE)
        if k in ('F','CT','CS'):
            raw['logits'][k]=a
        if k in ('F','GT','GS'):
            raw['reg'][k]=r
    return banks,raw


def export():
    tic = time.monotonic()
    m = detector()
    ix = pairing()
    models,opt = setup()
    path = A/'epoch-5.pt'
    z = restore(path,models,opt,INPUTS)
    assert z['steps']==700
    models.eval()
    banks = {k:{} for k in ['F',*models]}
    (A/'pre').mkdir()
    for lo in range(1400,2000,20):
        disk()
        raw = []
        for j,x in enumerate(tokens(lo)):
            i = lo+j
            b,r = predict(m,models,i,read(i,ix),x)
            raw.append(r)
            for k,v in b.items():
                banks[k][r['key']]=v
        torch.save(raw,A/'pre'/f'{lo}.pt')
        if lo%100==0:
            print('export',lo,resources(tic))
    publish(A,banks,path,tic)


def smoke():
    # Training images only. No held-out label or view used for acceptance.
    tic = time.monotonic()
    m = detector()
    ix = pairing()
    models,opt = setup()
    f = A/'smoke'
    f.mkdir()
    b = torch.load(A/'train/0.pt',weights_only=True)
    losses = criterion(models,b)
    row = advance(models,opt,losses,0,700,.002)
    h = checkpoint(f,models,opt,1,1,INPUTS,[row])
    models,opt = setup()
    restore(f/'epoch-1.pt',models,opt,INPUTS)
    b = torch.load(A/'train/10.pt',weights_only=True)
    after = advance(models,opt,criterion(models,b),1,700,.002)
    banks,raw = predict(m,models,0,read(0,ix),tokens(0)[0])
    hist = {k:len(v) for k,v in banks.items()}
    write(f/'receipt.json',dict(loss_grad_lr=[row,after],sha=h,rows=hist,resources=resources(tic)))
    print(hist,resources(tic))


if __name__=='__main__':
    disk()
    if sys.argv[1]=='prepare':
        prepare('wait' in sys.argv)
    elif sys.argv[1]=='smoke':
        smoke()
    elif sys.argv[1]=='fit':
        fit(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='export':
        export()
