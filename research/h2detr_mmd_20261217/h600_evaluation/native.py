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


