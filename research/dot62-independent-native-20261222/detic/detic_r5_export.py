"""Prepares official single-view Detic model for authorized R5; no training and no annotations."""
import gzip,json,math,os,sys,time
from pathlib import Path
from detic_probe import ROOT,D,ART,PY,CLASS_MAP,lib_path,build,emit,need,pin,frames,DETIC
def main():
    need(Path(sys.executable)==PY and os.getenv('CUDA_VISIBLE_DEVICES')=='0' and os.getenv('MMD_QUEUE_RUN_TOKEN'),'R5 authorization')
    need('mmd-training-queue.service' in Path('/proc/self/cgroup').read_text(),'R5 tracking')
    need(os.path.samefile('/proc/self/fd/'+os.environ['MMD_GPU_LOCK_FD'],ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'),'R5 kernel lock')
    lib_path();os.chdir(DETIC)
    import torch, cv2, numpy as np
    from torchvision.ops import batched_nms
    from detectron2.data import transforms as T
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    need(torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_properties(0).name,'expected TX CUDA device')
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    c,last,meta=build(False,sys.argv[1]);last.cuda().eval()
    # Upstream reset_cls_test intentionally installs a plain tensor, not a buffer.
    from detic.modeling.utils import reset_cls_test
    reset_cls_test(last,str(DETIC/'datasets/metadata/lvis_v1_clip_a+cname.npy'),1203)
    need(all(p.cls_score.zs_weight.device.type=='cuda' for p in last.roi_heads.box_predictor),'registered CUDA classifier matrix')
    r=ROOT/'runs/research/astra-round7-yolo26m-p2-stock-e40-20261220a/h600/p2/e40'
    p=r/'receipt.json';pin(p,'7fc9938e576ec2b2943f124eeb4a3532767cb5a023e7176ddc894bb07e523960')
    with gzip.open(r/'candidates.jsonl.gz','rt') as f:
        pin(r/'candidates.jsonl.gz',json.loads(p.read_text())['candidate_sha256'])
        rgb={Path(z['image']).stem:(Path(z['image']).name,z['image_sha256']) for z in map(json.loads,f)}
    need(len(rgb)==600,'same H600 blind inventory')
    names=list(rgb);n=300
    augment=T.ResizeShortestEdge([640,640],640)
    out=ART/'h600-stock';out.mkdir(mode=0o700,exist_ok=True)
    trace={};start=time.monotonic()
    def generate(s):
        name,sha=rgb[s]
        f=ROOT/'datasets/Train2000/visible'/name;buf=f.read_bytes()
        import hashlib
        need(hashlib.sha256(buf).hexdigest()==sha,'original image bytes '+s)
        b=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR);need(b is not None,'source input')
        h,w=b.shape[:2]
        x=b[:,:,::-1] if c.INPUT.FORMAT=='RGB' else b
        x=augment.get_transform(x).apply_image(x)
        x=torch.as_tensor(x.astype('float32').transpose(2,0,1)).cuda()
        with torch.inference_mode():res=last([{'image':x,'width':w,'height':h}])[0]['instances']
        cat=res.pred_classes
        hist=[CLASS_MAP.get(j,-1) for j in cat.tolist()]
        cids=torch.tensor(hist,dtype=torch.int64,device='cuda')
        q=(cids>=0);boxes=res.pred_boxes.tensor[q];scores=res.scores[q];cids=cids[q]
        need(torch.isfinite(boxes).all() and torch.isfinite(scores).all(),'finite native boxes')
        j=batched_nms(boxes,scores,cids,.7)[:n]
        res=[]
        for (a,b,x,y),score,k in zip(boxes[j].tolist(),scores[j].tolist(),cids[j].tolist()):
            if x>a and y>b:res.append([int(k),(a+x)/(2*w),(b+y)/(2*h),(x-a)/w,(y-b)/h,float(score)])
        return res
    for first in range(0,600,25):
        ask=os.getenv('MMD_PAUSE_FILE')
        if ask and Path(ask).exists():return 75
        k=names[first:first+25];f=out/f'chunk-{first:03d}.json'
        if f.exists():
            z=json.loads(f.read_text());need(z['weight']==meta['weight_sha256'] and list(sorted(z['rows']))==sorted(k),'existing native chunk identity');c1=z['rows']
        else:
            c1={s:generate(s) for s in k}
            emit(f,dict(weight=meta['weight_sha256'],rows=c1))
        need(set(c1)==set(k),'fixed 25 images')
        trace.update(c1)
        mem=torch.cuda.max_memory_reserved();need(mem<=7.6*2**30,'actual torch reserved over agreed limit')
        print(json.dumps(dict(native_images=len(trace),reserved_bytes=mem,allocated_bytes=torch.cuda.max_memory_allocated(),wall_s=time.monotonic()-start)),flush=True)
    p=out/'native.json.gz'
    if not p.exists():
        t=p.with_name('.'+p.name+'.'+str(os.getpid()))
        b=json.dumps(trace,allow_nan=False,separators=(',',':')).encode()
        with t.open('xb') as f:f.write(gzip.compress(b,mtime=0));f.flush();os.fsync(f.fileno())
        os.link(t,p);t.unlink()
    with gzip.open(p,'rt') as f:need(json.load(f)==trace and len(trace)==600,'native independent readback')
    outrec=D/'complete.json';rec=dict(meta,outcome='DETIC_STOCK_H600_BLIND',images=600,raw_sha256=pin(p),labels_read=False,
        wall_s=time.monotonic()-start,gpu_reserved_bytes=torch.cuda.max_memory_reserved(),gpu_allocated_bytes=torch.cuda.max_memory_allocated(),training=False,score_floor_before_mapping=.30,own_nms=.50,mapped_nms=.70)
    if not outrec.exists():emit(outrec,rec)
    return 0
if __name__=='__main__':sys.exit(main())
