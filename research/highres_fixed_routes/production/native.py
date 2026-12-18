"""Label-free variant of the frozen 1280-clock H600 evaluator, with identical model/transform/postprocessing."""
import fcntl, gzip, hashlib, json, os, sys, time
from copy import deepcopy
from pathlib import Path
from sealed import ARM,ROOT,RUN,SOURCE,CONTRACTS,LIM,atomic,read,sha

pin=read(SOURCE/'detector.json')
PAIR=ROOT/'runs/research/ecdet-highres-fullimage-prep-20261217a/pair-v2-border-r1'
BASE=ROOT/'runs/research/ecdet-highres-fullimage-recovery-20261217a/result/1280-clock'

def producer(device):
    for path,h in pin['providers'].items():
        assert sha(ROOT/path)==h,path
    assert sha(BASE/'model.pth')==pin['checkpoint']
    m=read(BASE/'metadata.json')
    assert (m['updates'],m['exposures'],m['side'],m['parent_sha256'],m['model_sha256'])==(7569,7569,1280,pin['parent'],pin['checkpoint'])
    sys.path.insert(0,str(PAIR))
    import paired
    assert paired.ROOT==ROOT
    sys.path[:0]=[str(paired.DENSE),str(paired.SRC)]
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from engine.data.transforms import Compose
    from ecdet_adapter import native_to_rows
    cfg=paired.setup_config(paired.CONFIG,1280,device,RUN/'unused')
    ck=torch.load(BASE/'model.pth',map_location='cpu',weights_only=True,mmap=True)
    assert (ck['side'],ck['updates'],ck['parent_sha256'])==(1280,7569,pin['parent'])
    model=cfg.model
    model.load_state_dict(ck['ema']['module'],strict=True)
    post=cfg.postprocessor
    assert post.num_classes==12 and post.num_top_queries==300 and not post.deploy_mode and post.use_focal_loss
    ops=deepcopy(cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops'])
    assert [p['type'] for p in ops]==['Resize','ConvertPILImage','Normalize'] and tuple(ops[0]['size'])==(1280,1280)
    return torch,model.to(device).eval(),post.to(device),Compose(ops,policy=None),native_to_rows

def predict(bundle,im,device):
    torch,model,post,tf,convert=bundle
    w,h=im.size
    x,_,_=tf(im,{},None)
    x=x.as_subclass(torch.Tensor).unsqueeze(0)
    assert x.dtype==torch.float32 and tuple(x.shape)==(1,3,1280,1280)
    with torch.inference_mode():
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            out=model(x.to(device))
        logits,boxes=out['pred_logits'].float(),out['pred_boxes'].float()
        assert torch.isfinite(logits).all() and torch.isfinite(boxes).all()
        size=torch.tensor([[w,h]],dtype=torch.float32,device=device)
        return convert(post(dict(pred_logits=logits,pred_boxes=boxes),size)[0],w,h)

def smoke():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from PIL import Image
    import numpy as np
    rng=np.random.default_rng(1280)
    im=Image.fromarray(rng.integers(0,256,(160,240,3),dtype=np.uint8))
    y=predict(producer('cpu'),im,'cpu')
    assert 0<len(y)<=300
    atomic(RUN/'real-cpu.json',dict(ok=True,checkpoint=pin['checkpoint'],output_sha=hashlib.sha256(repr(y).encode()).hexdigest(),
        output_rows=len(y),gpu_used=False,real_endpoint=True))

def export():
    assert read(RUN/'real-cpu.json')['checkpoint']==pin['checkpoint'] and read(RUN/'real-cpu.json')['ok']
    assert read(RUN/'anchor_fusion.json')['original_s0_exact_images']==1000
    lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),os.stat(lock))
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=float(os.environ['K_STAGE_DEADLINE']);start=time.monotonic()
    import torch
    assert torch.cuda.is_bf16_supported()
    torch.cuda.set_per_process_memory_fraction(min(1.,LIM['native_reserved']/torch.cuda.mem_get_info()[1]))
    from PIL import Image
    b=producer('cuda')
    ident=ROOT/'runs/data/mmd-test1000-identity/identity.json'
    dim=ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json'
    assert sha(ident)==CONTRACTS['identity_sha'] and sha(dim)==CONTRACTS['dimensions_sha']
    ids=read(ident);dims=read(dim)['dimensions'];names=ids['official_visible_ids']
    assert len(names)==len(set(names))==1000
    out=RUN/'native';out.mkdir(exist_ok=False);table={};loop=time.monotonic()
    for i,name in enumerate(names,1):
        assert Path(name).parts==('visible',Path(name).name)
        stem=Path(name).stem
        path=ROOT/'datasets/Test1000'/name
        ref=ids['files'][name]
        assert path.stat().st_size==ref['bytes'] and sha(path)==ref['sha256']
        with Image.open(path) as im:
            assert list(im.size)==dims[stem]
            rows=predict(b,im.convert('RGB'),'cuda')
        assert stem not in table and len(rows)<=300
        table[stem]=rows
        assert torch.cuda.max_memory_reserved()<=LIM['native_reserved']
        if i==32:
            elapsed=time.monotonic()-loop;left=deadline-time.monotonic();proj=elapsed*968/32*1.1+8
            atomic(RUN/'native_admission.json',dict(images=i,elapsed_s=elapsed,remaining_s=left,projected_s=proj,passed=proj<left))
            assert proj<left,'Projected native export beyond 240s cap'
        if i%100==0:print(i,'native images',flush=True)
    assert set(table)==set(dims)
    candidate=out/'candidates.json.gz'
    tmp=out/'partial.gz'
    with gzip.open(tmp,'xt',compresslevel=3) as f:json.dump(table,f,allow_nan=False)
    tmp.replace(candidate)
    atomic(out/'report.json',dict(arm=ARM,checkpoint_sha256=pin['checkpoint'],candidate_sha256=sha(candidate),identity_sha256=sha(ident),
        dimensions_sha256=sha(dim),images=1000,rows=sum(map(len,table.values())),views=['native_rgb1280'],labels_read=False,
        wall_seconds=time.monotonic()-start,cuda_reserved=torch.cuda.max_memory_reserved(),exit_code=0))

if __name__=='__main__':{'smoke':smoke,'export':export}[sys.argv[1]]()
