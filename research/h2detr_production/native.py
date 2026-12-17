"""H2-DETR EMA v1 → canonical native rows. No download/automatic dispatch."""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

PIN = "decdc730f7b0a711d5f36fcd1bb0b4713b73b694"
SIZE = 1024
MODES = ("id", "hflip")
MEAN, STD = (.485,.456,.406), (.229,.224,.225)
CONFIGS = {
    "M": ("configs/visdrone/h2detr_m_visdrone.yml","configs/h2detr/h2detr_m.yml"),
    "L": ("configs/h2detr/h2detr_l.yml",),
    "X": ("configs/h2detr/h2detr_x.yml",),
}
CLASSES=("person","boat","animal","seat","sign","bicycle","car","ball","light","garbage can","uav","tricycle")


def to_rows(labels, boxes, scores, flipped=False):
    """Postprocessor is called with ones, so xyxy here are normalized already."""
    if not len(labels)==len(boxes)==len(scores)<=300:
        raise ValueError("native top300 shape")
    out=[]
    for k,(a,b,c,d),p in zip(labels,boxes,scores):
        if not (0<=k<len(CLASSES) and k==int(k) and all(map(math.isfinite, (a,b,c,d,p))) and 0<=p<=1):
            raise ValueError("invalid detector output")
        if flipped: a,c=1-c,1-a
        a,b,c,d=(min(1.,max(0.,v)) for v in (a,b,c,d))
        if c>a and d>b: out.append([int(k),(a+c)/2,(b+d)/2,c-a,d-b,float(p)])
    return out


def load_bundle(root, spec, device):
    import torch
    import torchvision.transforms as transforms
    from sealed import sha
    upstream=(root/spec['upstream']).resolve()
    cfgpath=spec['config']
    if cfgpath not in CONFIGS[spec['variant']]:
        raise ValueError("invalid frozen config for variant")
    source=upstream.parent/spec['upstream_manifest']
    assert sha(source)==spec['upstream_manifest_sha256']
    seal=json.loads(source.read_text())
    assert seal['source_commit']==PIN
    assert all(sha(upstream/k)==v for k,v in seal['files'].items())
    actual={str(p.relative_to(upstream)) for p in upstream.rglob('*') if p.is_file()
            and p.suffix in ('.py','.yaml','.yml') and '__pycache__' not in p.parts}
    assert actual=={k for k in seal['files'] if Path(k).suffix in ('.py','.yaml','.yml')}
    sys.path.insert(0,str(upstream))
    from engine.core import YAMLConfig
    kw=dict(skip_load_backbone=True, num_classes=12, remap_mscoco_category=False,
            eval_spatial_size=[SIZE,SIZE])
    cfg=YAMLConfig(str(upstream/cfgpath),**kw)
    # Disable any checkpoint download configured by upstream.
    section=cfg.yaml_cfg.get("HierarchicalHybridViTAdapter")
    if section is None: raise ValueError("missing official backbone config")
    section.update(weights_path=None,skip_load_backbone=True)
    weight=root/spec['endpoint']
    assert sha(weight)==spec['endpoint_sha256']
    ck=torch.load(weight,map_location="cpu",weights_only=True)
    assert (ck['source_commit'],ck['variant'],ck['image_size'],ck['num_classes'])==(PIN,spec['variant'],SIZE,12)
    assert ck['parent_sha256']==spec['parent_sha256']
    assert ck['optimizer_steps']==ck['ema']['updates']==spec['optimizer_steps']>0
    model=cfg.model
    model.load_state_dict(ck["ema"]["module"],strict=True)
    post=cfg.postprocessor
    assert post.use_focal_loss and post.num_classes==12 and not post.remap_mscoco_category and post.num_top_queries==300
    tf=transforms.Compose([transforms.Resize((SIZE,SIZE),interpolation=transforms.InterpolationMode.BILINEAR),
                           transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    return model.eval().to(device),post.eval().to(device),tf


def views(bundle, image, device):
    import torch
    from PIL import Image
    model,post,tf=bundle
    x=tf(image)
    size=torch.ones((1,2),device=device)
    rows=[]
    with torch.inference_mode():
        # PIL flip occurs in original space; inverse maps normalized x exactly.
        for name in MODES:
            flipped=name=="hflip"
            x0=tf(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)) if flipped else x
            native=model(x0[None].to(device))
            res=post(native,size)[0]
            rows+=to_rows(res["labels"].tolist(),res["boxes"].tolist(),res["scores"].tolist(),flipped)
    return rows


def loaded(spec, device):
    import torch
    from sealed import ROOT
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    return load_bundle(ROOT,spec,device)


def smoke():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from PIL import Image
    from sealed import RUN, SOURCE, atomic,read
    spec=read(SOURCE/'detector.json')
    t=time.monotonic(); c=time.process_time()
    pred=views(loaded(spec,'cpu'),Image.new('RGB',(241,159),(17,91,212)),'cpu')
    assert 0<len(pred)<=600
    atomic(RUN/'real-cpu.json',dict(ok=True,endpoint=spec['endpoint_sha256'],
           native_rows=len(pred),received_views=list(MODES),gpu_used=False,
           output_sha=hashlib.sha256(repr(pred).encode()).hexdigest(),
           wall_s=time.monotonic()-t,cpu_s=time.process_time()-c))


def export():
    from PIL import Image
    from sealed import ROOT,RUN,SOURCE,CONTRACTS,LIM,read,sha,atomic
    spec=read(SOURCE/'detector.json')
    assert spec['production_approval']==read(SOURCE/'ready.json')['approval']
    cpu=read(RUN/'real-cpu.json')
    assert cpu['ok'] and cpu['endpoint']==spec['endpoint_sha256']
    assert read(RUN/'anchor_fusion.json')['original_s0_exact_images']==1000
    lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),os.stat(lock))
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=float(os.environ['K_STAGE_DEADLINE']); t0=time.monotonic()
    import torch
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1.,LIM['reserved']/total))
    model=loaded(spec,'cuda')
    ip=ROOT/'runs/data/mmd-test1000-identity/identity.json'
    dp=ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json'
    assert sha(ip)==CONTRACTS['identity_sha'] and sha(dp)==CONTRACTS['dimensions_sha']
    ids=read(ip); dims=read(dp)['dimensions']; names=ids['official_visible_ids']
    assert len(names)==len(set(names))==1000
    run=RUN/'native';run.mkdir(exist_ok=False);ret={}; t=time.monotonic()
    for i,name in enumerate(names,1):
        assert Path(name).parts==('visible',Path(name).name)
        p=ROOT/'datasets/Test1000'/name
        stem=p.stem; record=ids['files'][name]
        assert p.stat().st_size==record['bytes'] and sha(p)==record['sha256']
        with Image.open(p) as im:
            assert list(im.size)==dims[stem] and stem not in ret
            ret[stem]=views(model,im.convert('RGB'),'cuda')
        assert torch.cuda.max_memory_reserved()<=LIM['reserved']
        if i==32:
            proj=(time.monotonic()-t)*968/32*1.10+8
            atomic(RUN/'native_admission.json',dict(images=i,projected_s=proj,remaining_s=deadline-time.monotonic(),
                   passed=proj<deadline-time.monotonic()))
            assert proj<deadline-time.monotonic(),'Native export projected above lock cap'
        if i%100==0: print(i,'H2-DETR native TTA images',flush=True)
    assert set(ret)==set(dims)
    pp=run/'candidates.json.gz'
    with gzip.open(pp,'xt') as f:json.dump(ret,f,allow_nan=False)
    atomic(run/'report.json',dict(arm='H2',checkpoint_sha256=spec['parent_sha256'],endpoint_sha256=spec['endpoint_sha256'],
           candidate_sha256=sha(pp),identity_sha256=sha(ip),dimensions_sha256=sha(dp),images=1000,
           rows=sum(map(len,ret.values())),modalities=['visible'],views=list(MODES),prec='fp32',labels_read=False,
           wall_seconds=time.monotonic()-t0,cuda_reserved=torch.cuda.max_memory_reserved(),exit_code=0))


if __name__=='__main__':{'smoke':smoke,'export':export}[sys.argv[1]]()
