"""Native detail target bank. H and L use exactly the same physical crop.
All teacher and target work is training-only and all data are from A700.
"""
import json, time, os, sys, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from nd_stage1_trainer import A,FA,CK,W,ROOT,JOB,read,write,sha,CAP,esc_save

def window(w,h,boxes):
    # Box coordinates live on the original image edges, not pixel centers.
    elig=[]
    for ann in boxes:
        if ann.get('iscrowd',0):continue
        x,y,b,d=ann['bbox']
        l,t,r,z=max(0,x)/w,max(0,y)/h,min(w,x+b)/w,min(h,y+d)/h
        if min(r-l,z-t)*1024<1 or min(r-l,z-t)*1024>32 or min((r-l)*w,(z-t)*h)<1:continue
        elig.append((l,t,r,z,ann['category_id'],ann['id']))
    corners=[(0,0),(.375,0),(0,.375),(.375,.375)]
    groups=[[b for b in elig if b[0]>=x and b[1]>=y and b[2]<=x+.625 and b[3]<=y+.625] for x,y in corners]
    idx=max(range(4),key=lambda k:len(groups[k]))
    x,y=corners[idx]
    return [x,y,x+.625,y+.625],groups[idx]

def raster(img,win):
    # PIL bilinear, single color conversion. Same 5/8 field and 1024 output.
    def sample(i):return i.resize((1024,1024),Image.Resampling.BILINEAR,
                                   box=tuple(a*b for a,b in zip(win,i.size*2)))
    h=sample(img)
    l=sample(img.resize((1024,1024),Image.Resampling.BILINEAR))
    return torch.stack([pil_to_tensor(i) for i in (h,l)])

def grids(boxes,win,flip):
    b=torch.tensor([v[:4] for v in boxes],dtype=torch.float32)
    t=torch.tensor([(i+.5)/3 for i in range(3)])
    u,v=torch.meshgrid(t,t,indexing='xy')
    p=b[:,None,:2]+(b[:,None,2:]-b[:,None,:2])*torch.stack([u,v],dim=2).reshape(1,9,2)
    q=(p-torch.tensor(win[:2]))/.625
    if flip:
        p[...,0]=1-p[...,0];q[...,0]=1-q[...,0]
        b[:,[0,2]]=1-b[:,[2,0]]
    assert p.min()>=0 and p.max()<=1 and q.min()>=0 and q.max()<=1
    xywh=torch.cat([(b[:,2:]+b[:,:2])*.5,b[:,2:]-b[:,:2]],dim=1)
    return (2*p-1,2*q-1,xywh)
def extract(z,gr):
    assert z.shape[1:]==(256,128,128)
    return F.grid_sample(z.float(),gr.float(),padding_mode='border',align_corners=False,mode='bilinear').permute(0,2,3,1)
def run():
    start=time.monotonic()
    from nd_stage1_trainer import SOURCES
    assert sha(CK)==W and all(sha(p)==v for p,v in SOURCES.items())
    import quality
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(CAP/torch.cuda.get_device_properties(0).total_memory)
    cfg=quality.cfg()
    for item in ('val_dataloader','evaluator'):cfg.yaml_cfg.pop(item,None)
    assert Path(cfg.yaml_cfg['train_dataloader']['dataset']['ann_file'])==A
    folder=Path(cfg.yaml_cfg['train_dataloader']['dataset']['img_folder'])
    model=cfg.model
    ck=torch.load(CK,map_location='cpu',weights_only=False)
    assert ck['last_epoch']==49 and ck['ema']['updates']==17500
    model.load_state_dict(ck['ema']['module'],strict=True);del ck
    model.eval().requires_grad_(False).cuda()
    a=read(A)
    frames={i['id']:i for i in a['images']};assert len(frames)==700
    anns={k:[] for k in frames}
    for obj in a['annotations']:anns[obj['image_id']].append(obj)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    bank={};log={};start=time.monotonic();total=0;diffs=0
    for k,i in frames.items():
        w,h=i['width'],i['height']
        win,boxes=window(w,h,anns[k])
        log[k]=dict(window=win,ids=[v[5] for v in boxes])
        if not boxes:continue
        with Image.open(folder/i['file_name']) as f:
            assert f.size==(w,h)
            images=raster(f.convert('RGB'),win)
        assert images.shape==(2,3,1024,1024)
        dat=(images.cuda().float()/255-mean)/std
        bank[k]={}
        for flip in [False,True]:
            st,te,xywh=grids(boxes,win,flip)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                feat=model.forward_features(dat.flip(-1) if flip else dat)[0]
            tid=extract(feat,te[None].expand(2,-1,-1,-1).contiguous().cuda()).cpu().contiguous()
            assert torch.isfinite(tid).all() and tid.norm(dim=-1).min()>0
            diffs+=int(not torch.equal(tid[0],tid[1]))
            bank[k][flip]=(st,xywh,torch.tensor([v[4] for v in boxes]),tid)
        total+=len(boxes)
        if len(bank)%50==0:print('TEACHERS',len(bank),total,time.monotonic()-start,flush=True)
        assert torch.cuda.max_memory_reserved()<=CAP
    assert total>0 and diffs>0
    esc_save(JOB/'bank.pt',bank)
    write(JOB/'windows.json',log)
    write(JOB/'teachers.json',dict(checkpoint=W,images=700,supported=len(bank),objects=total,
        orientations_differ=diffs,targets=sha(JOB/'bank.pt'),windows=sha(JOB/'windows.json'),
        reserved=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-start))

def tag_flip(mod,args,out):
    # No RNG drawn; v2 returns the same PIL instance iff flip skipped.
    assert isinstance(args[0][0],Image.Image) and isinstance(out[0],Image.Image)
    out[1]['nd_flip']=torch.tensor(int(args[0][0] is not out[0]))

class Distill:
    def __init__(self,net,native,arm):
        self.arm=arm
        assert arm in ('H','L')
        flips=[m for m in native.dataset._transforms.transforms if type(m).__name__=='RandomHorizontalFlip']
        assert len(flips)==1
        flips[0].register_forward_hook(tag_flip)
        assert sha(JOB/'bank.pt')==read(JOB/'teachers.json')['targets']
        self.bank=torch.load(JOB/'bank.pt',map_location='cpu',weights_only=False)
        self.digest=hashlib.sha256();self.n=0;self.total=0.;self.verified=False
        def tap(m,args,out):self.z=out[0]
        net.encoder.register_forward_hook(tap)
    def prepare(self,targets):
        self.work=[]
        for i,t in enumerate(targets):
            k=int(t['image_id'].item());flip=bool(t.pop('nd_flip').item())
            self.digest.update(f'{k}:{int(flip)};'.encode())
            if k not in self.bank:continue
            st,xy,c,tid=self.bank[k][flip]
            err=(xy[:,None]-t['boxes'][None]).abs().amax(2)
            assert (((err<2e-6)&(c[:,None]==t['labels'][None])).any(1)).all(),('GT correspondence',k,flip)
            self.work.append((i,st,tid[int(self.arm=='L')]))
    def augment(self,loss):
        z=self.z; self.z=None
        if not self.work:return loss
        assert z.requires_grad
        zs=[];ts=[]
        for i,st,t in self.work:
            zs.append(extract(z[i:i+1],st[None].cuda())[0]);ts.append(t)
        v=torch.cat(zs);t=torch.cat(ts).cuda()
        aux=(1-F.cosine_similarity(v,t,dim=-1,eps=1e-8)).mean()
        if not self.verified:
            g=torch.autograd.grad(aux,v,retain_graph=True)[0].norm()
            assert torch.isfinite(g) and g>0
            print('FIRST_DISTILL',self.arm,len(v),float(aux.detach()),float(g),flush=True)
            self.verified=True
        self.n+=len(v);self.total+=float(aux.detach())*len(v)
        return loss+aux
    def seal(self,do):
        assert self.verified and self.n==read(JOB/'teachers.json')['objects']*2
        write(do/'aux.json',dict(arm=self.arm,objects=self.n,flip_order_sha256=self.digest.hexdigest(),
            average_cosine_loss=self.total/self.n,coefficient=1.,teacher_sha256=read(JOB/'teachers.json')['targets']))
if __name__=='__main__':run()
