"""Cache one frozen DINOv2 pass, no annotations. COCO detection weights are not used."""
from points import HERE,DATA,train,val,cv2,hashlib,np,resource,sys,time
import torch
from transformers import Dinov2Model

# facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056
DONOR='ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
H,W=18,32

def load():
    assert hashlib.sha256((HERE/'donor/model.safetensors').read_bytes()).hexdigest()==DONOR
    model,info=Dinov2Model.from_pretrained(HERE/'donor',local_files_only=True,output_loading_info=True)
    assert not any(info.values()),info
    return model.requires_grad_(False).eval()

def image(p):
    c=cv2.imread(str(DATA/'visible'/p.name))
    d=cv2.imread(str(DATA/'depth'/p.name),cv2.IMREAD_UNCHANGED)
    assert d.shape[:2]==c.shape[:2]
    rgb=cv2.resize(c,(14*W,14*H),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    rgb=(torch.from_numpy(rgb).float()/255.-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    f=np.zeros((H*2,W*2,2),np.float32)
    if d.ndim==2 and d.dtype==np.uint16:
        m=(d>0).astype('f')
        f[:,:,0]=cv2.resize(m,(W*2,H*2),interpolation=cv2.INTER_AREA)
        # Mean log raw code on valid pixels only. No metric distance assumptions.
        mass=cv2.resize(np.log(np.maximum(d.astype('f'),1)/8000.)*m,(W*2,H*2),interpolation=cv2.INTER_AREA)
        np.divide(mass,f[:,:,0],out=f[:,:,1],where=f[:,:,0]>0)
    else:
        assert d.dtype==np.uint8 and d.ndim==3
    return rgb.permute(2,0,1),f

@torch.inference_mode()
def cache(lo,hi):
    model=load()
    tic=time.monotonic()
    files=train+val
    for j in range(lo,hi,20):
        end=min(hi,j+20)
        a=HERE/f'patch-{j}.npz'
        assert not a.exists()
        xs,ds=[],[]
        for p in files[j:end]:
            rgb,dep=image(p)
            feat=model(rgb[None]).last_hidden_state[0,1:].reshape(H,W,384)
            assert torch.isfinite(feat).all() and np.isfinite(dep).all()
            xs.append(feat.numpy().astype('float16'))
            ds.append(dep)
        np.savez(a,x=xs,d=ds,stems=[p.stem for p in files[j:end]])
        if end%100==0 or end==hi:
            print(end,round(time.monotonic()-tic,2),round(time.process_time(),2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    cache(*map(int,sys.argv[1:]))
