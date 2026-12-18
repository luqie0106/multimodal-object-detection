"""H600 RGB export of *only* the historical VP12 V0 endpoint; no evaluation labels."""
from pathlib import Path
import fcntl
import gzip
import hashlib
import json
import os
import sys
import time

ROOT=Path('/home/luqie/projects/mmd')
RUN=Path(__file__).resolve().parent
DEV=ROOT/'runs/research/yoloe-vp12-20261217a'
OWL=ROOT/'runs/research/owlv2-h600-20261218a'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
AUTH='Sentinel_3d9fddaf57748191892f799db707e540'
OWL_AUTH='Sentinel_ca431d511d848191a7c73bb0ea41e649'
RECIPE='d07bfe0620087d51d05f6c9df38e0d7506240ab7'
CUDA_MAX=int(3.5*(1<<30))
V0_ROWS='V0-H600.jsonl.gz'
sys.path.insert(0,str(ROOT))

def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,d):
    tmp=p.with_suffix(p.suffix+'.part')
    with tmp.open('x') as f:
        json.dump(d,f,sort_keys=True,indent=2,allow_nan=False,default=lambda a:a.tolist());f.write('\n')
    assert not p.exists()
    tmp.rename(p)
def manifest():
    from e05_competition_eval import validation_images,CLASSES
    spec=read(ROOT/'mmd_r38_r39_v16.json')
    dims=read(ROOT/spec['dimensions']['path'])
    data=ROOT/'datasets/Train2000'
    images=validation_images(ROOT/spec['manifest']['path'],data)
    rows=[(i.stem,i,dims[i.stem]) for i in images]
    assert len(rows)==len(dims)==len({x[0] for x in rows})==600 and set(dims)=={x[0] for x in rows}
    assert all(p.parent==data/'visible' and p.is_file() and len(d)==2 and min(d)>0 for _,p,d in rows)
    return rows,CLASSES
def cg():
    return Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['VP12_APPROVAL']==AUTH
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),os.stat(LOCK))
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic();end=float(os.environ['GPU_DEADLINE'])
    import cv2
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(CUDA_MAX/torch.cuda.get_device_properties(0).total_memory,0)
    sys.path.insert(0,str(DEV))
    from vp12 import S,CLASSES,boxes,convert,fold,item,load_checkpoint
    rows,classes=manifest()
    assert S==1024 and classes==CLASSES and len(CLASSES)==12
    pin=read(RUN/'old-detector.json')
    proto=torch.load(DEV/'result/Final10.pt',map_location='cpu',weights_only=True)
    assert (proto['used_source'],proto['steps'],proto['epoch'])==(pin['checkpoint'],3500,10)
    pe=proto['prototypes']
    assert list(pe.shape)==[1,12,512] and proto['counts'].tolist()==[378,22,271,141,135,65,149,31,143,87,49,6]
    assert torch.isfinite(pe).all() and torch.allclose(pe.norm(dim=-1),torch.ones(1,12),atol=1e-5)
    del proto
    src,_=load_checkpoint(DEV/'yoloe-11l-seg.pt',device='cpu',fuse=False)
    m,n,drop=convert(src)
    assert (n,drop)==(1108,62)
    del src,_
    m=m.to('cuda:0')
    # Exactly V0: only fold sealed visual prototypes. Never restore/retrain its V1 box or class head.
    fold(m,pe.to('cuda:0'));m.eval().requires_grad_(False)
    torch.cuda.synchronize();loaded=time.monotonic();count=0
    part=RUN/(V0_ROWS+'.part')
    with torch.inference_mode(), gzip.open(part,'xt',compresslevel=3) as f:
        for i,(stem,p,dim) in enumerate(rows,1):
            assert time.monotonic()<end-5,('GPU deadline',i)
            img=cv2.imread(str(p),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            assert img is not None and list(img.shape[1::-1])==dim,(stem,dim)
            x,_,meta=item(img,[],S)
            raw=m(x.to('cuda:0')[None].float()/255)[0]
            assert torch.isfinite(raw).all() and len(raw.shape)==3
            native=boxes(raw,meta)
            assert len(native)<=300
            count+=len(native)
            f.write(json.dumps([stem,dim,[[j,b.category,*b.xywh,b.confidence] for j,b in enumerate(native)]],
                                allow_nan=False,separators=(',',':'))+'\n')
            assert torch.cuda.max_memory_reserved()<=CUDA_MAX
            if i==32 or i%100==0:
                torch.cuda.synchronize();now=time.monotonic()
                if i==32:
                    remain=(now-loaded)*(600-i)/i*1.20
                    save(RUN/'admission32.json',dict(images=32,startup_s=loaded-start,first32_s=now-loaded,
                        forecast_remaining_gpu_s=remain,remaining_gpu_s=end-now,rows=count,
                        ram_peak=int((cg()/'memory.peak').read_text()),cuda_reserved=torch.cuda.max_memory_reserved()))
                    assert remain+6<end-now,'32-image +20% GPU forecast exceeds 2-minute lock'
                print('VP12 V0 H600',i,round(now-start,3),flush=True)
    dest=RUN/V0_ROWS
    assert not dest.exists();part.rename(dest)
    spec=read(ROOT/'mmd_r38_r39_v16.json')
    save(RUN/'native-v0.json',dict(approval=AUTH,variant='V0',images=600,rows=count,
      checkpoint_sha256=pin['checkpoint'],endpoint_container_sha256=pin['endpoint'],prototype_counts=[378,22,271,141,135,65,149,31,143,87,49,6],
      classes=list(CLASSES),forward='RGB stride-letterbox 1024 FP32, prototype-only',native_nms=.70,confidence_floor=.001,top300=300,
      candidate_sha256=sha(dest),official_h600_manifest_sha256=sha(ROOT/spec['manifest']['path']),
      h600_dimensions_sha256=sha(ROOT/spec['dimensions']['path']),cuda_reserved=torch.cuda.max_memory_reserved(),
      row_identity='stable post-NMS ordinal',labels_read=False,h600_training=False,test1000=False))

if __name__=='__main__':main()
