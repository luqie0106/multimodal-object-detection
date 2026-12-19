"""One offline H600 candidate export from a verified E10; independent of trainer."""
from __future__ import annotations
import gzip
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import runtime as R

LEGACY=R.ROOT/'runs/research/astra-h2detr-h600-prep-20261218a'
MANIFEST_SHA='0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
sys.path.insert(1,str(LEGACY))
M=R.module(LEGACY/'h2_h600.py','validated_h2_h600_m_scorer')


def chunk(p,a):
    tmp=p.with_suffix('.pending')
    with gzip.open(tmp,'xt',compresslevel=3) as f:
        json.dump(a,f,separators=(',',':'),allow_nan=False)
    with tmp.open('rb') as f:os.fsync(f.fileno())
    os.link(tmp,p);R.fsync_dir(p.parent);tmp.unlink()


def export(tag):
    R.child_gate(tag,mode='export')
    R.must(os.getenv('CUDA_VISIBLE_DEVICES')=='0','export requires the exact safe GPU unit')
    pin=R.evidence()[-1]
    R.must(pin['optimizer_steps']==7000,'only verified E10 may export')
    import torch
    from torchvision import transforms
    from PIL import Image
    from continuation import fit_source,load_verified
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    _,val,stems=M.dataset_contract(R.ROOT)
    z,_=load_verified(torch,R.ART/pin['checkpoint'],pin['sha256'],7000)
    fit=fit_source(); cfg=fit.cfg_variant('X','cuda')
    model=cfg.model
    model.load_state_dict(z['ema']['module'],strict=True)
    model.eval().cuda()
    post=cfg.postprocessor.eval().cuda()
    R.must(post.use_focal_loss and post.num_top_queries==300 and post.num_classes==12
           and not post.remap_mscoco_category,'candidate interface drift')
    del z
    tf=transforms.Compose([transforms.Resize((1024,1024),interpolation=transforms.InterpolationMode.BILINEAR),
                  transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    bundle=(model,post,tf)
    e=R.OUT/'h600';e.mkdir(mode=0o700)
    d=e/'chunks';d.mkdir(mode=0o700)
    rgb=R.ROOT/'datasets/Train2000/visible'
    t=time.monotonic()
    rows={};part={};parts=[]
    for i,s in enumerate(stems,1):
        R.must(R.remaining()>12 and not Path(os.environ['H2X_PAUSE']).exists(),
               'stopping H600; preserve previously sealed chunks')
        v=val[s]
        with Image.open(rgb/v['file_name']) as im:
            R.must(im.size==(v['width'],v['height']),'H600 original dimension mismatch')
            x=M.native_rows(bundle,im.convert('RGB'),'cuda',('id','hflip'))
        R.must(all(0<=len(xx)<=300 for xx in x.values()),'unexpected native candidate count')
        part[s]=rows[s]=x
        if i%32==0 or i==600:
            p=d/f'{i:03d}.json.gz';chunk(p,part)
            pp=dict(path=p.name,sha256=R.sha(p),images=len(part),last_index=i,endpoint_sha256=pin['sha256'])
            R.publish(p.with_suffix('.meta.json'),pp);parts.append(pp)
            part={}
        if i==32:
            projection=(time.monotonic()-t)/32*568*1.10+20
            R.publish(e/'export-projection.json',dict(images=i,projection_s=projection,remaining_s=R.remaining(),
                      passed=projection<R.remaining(),prior_verified_epoch=10))
            R.must(projection<R.remaining(),'insufficient remaining budget for H600; E10 stays valid')
    R.must(list(rows)==stems and len(rows)==600,'bad H600 exact coverage')
    p=e/'native.json.gz';chunk(p,rows)
    R.publish(e/'native.receipt.json',dict(status='H600_CANDIDATES_COMPLETE',images=600,train_overlap=0,
        endpoint_sha256=pin['sha256'],weights=pin['sha256'],steps=7000,raw_sha256=R.sha(p),
        model_source=fit.SOURCE_COMMIT,manifest_sha256=M.MAN_SHA,views=['id','hflip'],mode='FP32',
        views_frozen_before_scoring=True,mode_ratio='no sweep',chunks=parts,wall_s=time.monotonic()-t,
        reserved_bytes=torch.cuda.max_memory_reserved(),allocated_bytes=torch.cuda.max_memory_allocated()))


def score(out,expected):
    """Separate CPU process, not a GPU FIFO stage. Call under the existing CPU guard."""
    R.must(os.getenv('CUDA_VISIBLE_DEVICES')=='' and out.parent==R.OUT,'score must run in isolated CPU directory')
    p=R.OUT/'h600'/'native.receipt.json'; j=R.read(p)
    end=R.evidence()[-1]
    R.must(R.sha(p)==expected and j['images']==600 and j['endpoint_sha256']==end['sha256']
           and j['steps']==end['optimizer_steps']==7000,'not the sealed X E10 H600 output')
    src=R.OUT/'h600'/'native.json.gz'
    R.must(R.sha(src)==j['raw_sha256'],'wrong frozen prediction bank')
    out.mkdir(mode=0o700)
    os.link(p,out/'native.receipt.json');os.link(src,out/'native.json.gz')
    M.WEIGHT=end['sha256'];M.STEPS=7000
    M.score(SimpleNamespace(root=R.ROOT,out=out,stage2=M.STAGE2))


if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='export':export(a[1])
    elif a[0]=='score':score(Path(a[1]).resolve(),a[2])
    else:raise SystemExit('bad H600 action')
