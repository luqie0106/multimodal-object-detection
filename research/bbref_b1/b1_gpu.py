"""BBRefinement B1 mechanism port; use the existing TX serial GPU service."""
import hashlib, json, random, time
from pathlib import Path
START = time.monotonic()
from collections import defaultdict
import cv2 as cv
import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
RUN = ROOT/"runs/research"
SPLIT = RUN/"c3r-20261214a"
RGB = ROOT/"datasets/Train2000/visible"
W0 = RUN/"r24-a-20261215/parents.npz"
INIT = HERE/"tf_efficientnet_b1_ns-99dd0c41.pth"
ASSETS = {SPLIT/"A.json":"69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665",
          SPLIT/"B.json":"3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a",
          W0:"fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a",
          INIT:"99dd0c41987381eed7d4082c55deda714e85a44ca7f1d244a30627b17d18768c"}
SIZE, BATCH, EPOCHS, SEED = 240, 30, 70, 20261217
GPU_S, RESERVED = 1800., int(6.5*1024**3)
cv.setNumThreads(0)

def record(name,d):
    p=HERE/name
    q=p.with_suffix(".tmp")
    q.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    q.replace(p)

def image(f,wh):
    p=RGB/f
    a=cv.imread(str(p), cv.IMREAD_COLOR)
    if a is None or tuple(a.shape[1::-1])!=tuple(wh):
        raise RuntimeError(f"RGB identity/dimensions: {p}, expected {wh}")
    return cv.cvtColor(a, cv.COLOR_BGR2RGB)

def crop(im, origin, high):
    x,y=map(int,origin); X,Y=map(int,high)
    if x>=X or y>=Y: return None
    v=im[y:Y,x:X]
    h,w=v.shape[:2]
    mult=SIZE/max(w,h)
    size=(SIZE,max(1,int(h*mult))) if w>=h else (max(1,int(w*mult)),SIZE)
    v=cv.resize(v,size,interpolation=cv.INTER_CUBIC)
    return cv.copyMakeBorder(v,0,SIZE-v.shape[0],0,SIZE-v.shape[1],cv.BORDER_CONSTANT,None,0)

def context(category, center):
    c=np.zeros(14,np.float32); c[int(category)]=1; c[-2:]=center
    return c

def read_split(part):
    d=json.loads((SPLIT/f"{part}.json").read_text())
    rows={int(r["id"]):(r["file_name"],(r["width"],r["height"])) for r in d["images"]}
    assert len(rows)==700 and len({Path(r[0]).stem for r in rows.values()})==700
    return rows, d["annotations"] if part=="A" else None

class Train(Dataset):
    def __init__(self, rows, labels):
        by=defaultdict(list)
        for a in labels:
            x,y,w,h=a["bbox"]
            box=np.array([x,y,x+w,y+h],float)
            assert a["category_id"] in range(12) and np.isfinite(box).all()
            W,H=rows[a["image_id"]][1]
            lo=np.clip(box[:2],0,[W-1,H-1]).astype(int)
            hi=np.clip(box[2:],0,[W-1,H-1]).astype(int)
            if (hi-lo>=10).all(): by[a["image_id"]].append((lo,hi,a["category_id"]))
        self.data=[(r,by[i]) for i,r in rows.items() if by[i]]
    def __len__(self): return len(self.data)
    def __getitem__(self,i):
        (f,wh), boxes=self.data[i]
        im=image(f,wh)
        lo,hi,k=random.choice(boxes)
        maxpad=((hi-lo)*.2).astype(int)
        origin=np.maximum(0,lo-np.array([random.randint(0,p) for p in maxpad]))
        high=np.minimum(np.array(wh)-1,hi+np.array([random.randint(0,p) for p in maxpad]))
        z=crop(im,origin,high)
        scale=(high-origin).max()
        b=(np.r_[lo,hi]-np.tile(origin,2))/scale
        if random.random()<.2:
            l,a,c=cv.split(cv.cvtColor(z,cv.COLOR_RGB2LAB))
            l=cv.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(l)
            z=cv.cvtColor(cv.merge([l,a,c]),cv.COLOR_LAB2RGB)
        if random.random()<.5:
            z=cv.flip(z,1); q=b[0]; b[0],b[2]=.999999-b[2],.999999-q
        hsv=cv.cvtColor(z,cv.COLOR_RGB2HSV).astype(np.float32)
        hsv+=np.array([random.randint(-i,i) for i in (20,40,50)])
        if random.random()<.4: hsv[...,1:]*=[random.uniform(.5,1.5),random.uniform(.5,1.5)]
        z=cv.cvtColor(hsv.clip(0,[179,255,255]).astype(np.uint8),cv.COLOR_HSV2RGB)
        c=context(k,(b[:2]+b[2:])/2+np.array([random.randint(-10,10) for _ in range(2)])/SIZE)
        return z,c,b.astype(np.float32)

class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=timm.create_model("tf_efficientnet_b1.ns_jft_in1k",pretrained=False,num_classes=0)
        self.meta=nn.Sequential(nn.Linear(14,256),nn.ReLU(),nn.Linear(256,1280),nn.ReLU())
        self.out=nn.Linear(1280,4)
        for m in (*self.meta,self.out):
            if isinstance(m,nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self,z,c):
        return self.out(self.visual(z)*self.meta(c)).sigmoid()

def box_loss(p,y):
    p=p.float()
    area=lambda x:(x[:,2:]-x[:,:2]).clamp_min(0).prod(1)
    inter=(torch.minimum(p[:,2:],y[:,2:])-torch.maximum(p[:,:2],y[:,:2])).clamp_min(0).prod(1)
    return 1.-(inter/(area(p)+area(y)-inter).clamp_min(1e-11)).mean()

def focus(im,source,k,wh):
    # Original 10% margin and upper-left cubic resize; pixels map with float crop offset.
    if not np.isfinite(source).all(): return None
    base=np.clip(source,0,np.tile(np.array(wh)-1,2))
    lo,hi=base[:2],base[2:]
    origin=np.maximum(0,lo-.1*(hi-lo))
    high=np.minimum(np.array(wh)-1,hi+.1*(hi-lo))
    z=crop(im,origin,high)
    if z is None: return None
    scale=(high-origin).max()
    c=context(k,((lo+hi)/2-origin)/scale)
    return z,c,origin,scale

def refine_image(model, im, normal, cls, wh, predict):
    w4=np.tile(wh,2)
    results=normal.copy()
    entries=[(i,focus(im,b*w4,k,wh)) for i,(b,k) in enumerate(zip(normal,cls))]
    entries=[(i,x) for i,x in entries if x is not None]
    if not entries: return results,0,0
    ii,q=zip(*entries)
    z,c,o,s=map(np.asarray,zip(*q))
    pred=predict(model,torch.from_numpy(z),torch.from_numpy(c))
    out=(pred*s[:,None]+np.tile(o,2))/w4
    finite=np.isfinite(out).all(1)
    out=np.clip(out,0,1)
    keep=finite&(out[:,2:]>out[:,:2]).all(1)
    results[np.array(ii)[keep]]=out[keep]
    return results,len(entries),int(keep.sum())

def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    for p,h in ASSETS.items():
        with p.open("rb") as f: assert hashlib.sha256(f.read()).hexdigest()==h,p
    ar,labels=read_split("A"); br,_=read_split("B")
    b={Path(f).stem:(f,wh) for f,wh in br.values()}
    assert not b.keys()&{Path(f).stem for f,_ in ar.values()}
    with np.load(W0) as z: p={k:z[k] for k in z.files}
    stems=p["stems"].tolist()
    assert set(b)==set(stems) and np.array_equal(p["dims"],[b[s][1] for s in stems])
    xywh=p["boxes"].reshape(700,100,4)
    old=np.concatenate([xywh[...,:2]-xywh[...,2:]/2,xywh[...,:2]+xywh[...,2:]/2],axis=2)
    cls=p["cls"].reshape(700,100)
    train=Train(ar,labels)
    loader=DataLoader(train,batch_size=BATCH,shuffle=True,num_workers=2,drop_last=True,persistent_workers=True,pin_memory=True)
    total=len(loader)*EPOCHS
    assert total>20
    model=Refiner()
    init=torch.load(INIT,map_location="cpu",weights_only=True)
    assert init.pop("classifier.weight").ndim==2 and init.pop("classifier.bias").ndim==1
    model.visual.load_state_dict(init,strict=True)
    del init
    cfg=model.visual.pretrained_cfg
    mean=torch.tensor(cfg["mean"],device="cuda")[None,:,None,None]
    std=torch.tensor(cfg["std"],device="cuda")[None,:,None,None]
    model.to(device="cuda",memory_format=torch.channels_last)
    optimizer=torch.optim.Adadelta(model.parameters(),lr=1.,rho=.95,eps=1e-7)
    def inp(z):
        return (z.to("cuda",non_blocking=True).permute(0,3,1,2).float().div(255)-mean)/std
    @torch.inference_mode()
    def predict(m,z,c):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return m(inp(z),c.to("cuda",non_blocking=True)).float().cpu().numpy()
    def status(seconds=0.):
        torch.cuda.synchronize()
        v=torch.cuda.max_memory_reserved()
        if v>RESERVED or time.monotonic()-START+seconds>=GPU_S:
            raise RuntimeError(f"resource stop: reserved={v}, elapsed={time.monotonic()-START:.2f}, remaining_estimate={seconds:.2f}")
    # Four A images, 100 author-shaped crops each; no B labels or model choices.
    sample=[]
    for (f,wh), boxes in train.data[:5]:
        base=np.vstack([np.r_[l,h] for l,h,_ in boxes])
        k=np.array([k for _,_,k in boxes]); ix=np.arange(100)%len(k)
        sample.append((f,wh,base[ix]/np.tile(wh,2),k[ix]))
    model.eval()
    itimes=[]
    for f,wh,x,k in sample:
        a=time.monotonic(); refine_image(model,image(f,wh),x,k,wh,predict); status(); itimes.append(time.monotonic()-a)
    infer_est=np.mean(itimes[1:])*700
    model.train()
    step=0
    for ep in range(EPOCHS):
        t=time.monotonic()
        for z,c,y in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                p4=model(inp(z),c.to("cuda",non_blocking=True))
                loss=box_loss(p4,y.to("cuda",non_blocking=True))
            loss.backward()
            # Check all grads without forcing one CUDA synchronization per tensor.
            norms=torch.stack([q.grad.detach().norm() for q in model.parameters() if q.grad is not None])
            if not (torch.isfinite(loss)&torch.isfinite(norms).all()).item(): raise RuntimeError("nonfinite update")
            what=model.out.weight.detach().clone() if step==0 else None
            optimizer.step()
            if step==0 and torch.equal(what,model.out.weight): raise RuntimeError("no initial box head update")
            step+=1
            if step==3: t3=time.monotonic()
            if step==20:
                sec=(time.monotonic()-t3)/17
                projection=1.2*((total-step)*sec+infer_est+5)
                record("admission.json",dict(steps=step,total=total,train_images=len(train),train_s_step=sec,
                                             A_infer_image_s=itimes,inference_s=infer_est,
                                             elapsed=time.monotonic()-START,reserved=torch.cuda.max_memory_reserved(),
                                             projected_remaining=projection))
                status(projection)
        spent=time.monotonic()-t
        status(max(0,1.2*((total-step)*spent/len(loader)+infer_est+5)))
        if (ep+1)%5==0 or ep==0: print(f"epoch {ep+1}/{EPOCHS}; updates {step}; loss {loss.item():.5f}; elapsed {time.monotonic()-START:.2f}",flush=True)
    assert step==total
    torch.save(model.state_dict(),HERE/"b1_final.pt")
    model.eval()
    out=old.copy()
    attempted=accepted=0; t=time.monotonic()
    for i,s in enumerate(stems):
        f,wh=b[s]
        out[i],n,a=refine_image(model,image(f,wh),old[i],cls[i],wh,predict)
        attempted+=n; accepted+=a
        if i in (7,31) or (i+1)%50==0:
            status(1.2*(699-i)*(time.monotonic()-t)/(i+1))
            print(f"B700 {i+1}/700: {attempted} crops, {accepted} accepted",flush=True)
    status()
    np.savez_compressed(HERE/"b1_boxes.npz",stems=stems,base=old.reshape(-1,4),xyxy=out.reshape(-1,4))
    record("gpu_receipt.json",dict(updates=step,total_slots=70000,crops=attempted,accepted=accepted,
                                   changed=int((out!=old).any(2).sum()),elapsed=time.monotonic()-START,
                                   reserved=torch.cuda.max_memory_reserved(),versions=[torch.__version__,cv.__version__,timm.__version__]))
if __name__=="__main__": main()

