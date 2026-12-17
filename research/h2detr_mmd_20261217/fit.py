"""H2-DETR production-oriented Train1400 transfer, no evaluation/test reads."""
import os,sys,math,time,hashlib,json,random,gc,copy,contextlib
from pathlib import Path
ROOT=Path('/home/luqie/projects/mmd')
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'upstream'
SOURCE_COMMIT='decdc730f7b0a711d5f36fcd1bb0b4713b73b694'
TRAIN=ROOT/'runs/data/mmd-r11-coco/train.json'
TRAIN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
RGB=ROOT/'datasets/Train2000/visible'
WEIGHTS=ROOT/'weights/pretrained/h2detr'
CAP=7200
HEADS=('decoder.enc_score_head.','decoder.dec_score_head.','decoder.denoising_class_embed.')
GEOMETRY={'decoder.anchors','decoder.valid_mask'}
MODELS={'M':('visdrone/h2detr_m_visdrone.yml','h2detr_visdrone_m.pth',10,1e-5),
        'X':('h2detr/h2detr_x.yml','h2detr_x.pth',80,2.5e-6),
        'L':('h2detr/h2detr_l.yml','h2detr_l.pth',80,5e-6)}
OFFICIAL={
 'M':(80080343,'a2a07513eed245bfccec1f78270666a8bc8e37a8c3ac2ccabde88490e1ba433b'),
 'X':(215074240,'131805924e34e666f7262be01dd7b433e58540f00996fe2e7a3d222d7b7f9777'),
 'L':(134169052,'2eca23f0265606f85db788c4afb72b4e834da530b049373ba16373a355c6f4aa')}
SEED=46
N=1024
def save_json(p,x):
    p=Path(p)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(x,allow_nan=False,indent=2)+'\n')
    t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def load_state(torch, p):
    d=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    if 'ema' in d:
        parent=d['ema']
        return parent.get('module',parent)
    return d['model'] if 'model' in d else d
def cfg_variant(v,dev):
    sys.path.insert(0,str(SOURCE))
    from engine.core import YAMLConfig
    x=YAMLConfig(str(SOURCE/'configs'/MODELS[v][0]),device=dev,resume=None,tuning=None)
    x.yaml_cfg['num_classes']=12
    x.yaml_cfg['remap_mscoco_category']=False
    x.yaml_cfg['eval_spatial_size']=[N,N]
    x.yaml_cfg['HierarchicalHybridViTAdapter']['skip_load_backbone']=True
    x.yaml_cfg['HierarchicalHybridViTAdapter']['weights_path']=None
    x.yaml_cfg['H2DETRCriterion']['matcher']['lap_backend']='scipy'
    x.reset_cfg()
    return x
def make(torch,v,dev,expected=None):
    cfg=cfg_variant(v,dev)
    m=cfg.model
    path=WEIGHTS/MODELS[v][1]
    # Complete pickle identity is recorded even if optional variant transfer is rejected.
    assert path.stat().st_size==OFFICIAL[v][0],('official weight incomplete',v)
    oldsha=sha(path)
    assert oldsha==OFFICIAL[v][1],('official release SHA mismatch',v)
    if expected is not None:assert expected==oldsha,'parent SHA changed since frozen admission'
    x=load_state(torch,path)
    y=m.state_dict()
    assert set(x)==set(y),(sorted(x.keys()-y.keys()),sorted(y.keys()-x.keys()))
    c=MODELS[v][2]
    replace=[]
    for k,t in y.items():
        if k in GEOMETRY:
            n=sum((N//s)**2 for s in (8,16,32))
            n0=sum((640//s)**2 for s in (8,16,32))
            assert tuple(t.shape)==(1,n,4 if k.endswith('anchors') else 1)
            assert tuple(x[k].shape)==(1,n0,4 if k.endswith('anchors') else 1)
            replace.append(k)
        elif k.startswith(HEADS):
            extra=int(k.startswith('decoder.denoising_class_embed.'))
            assert t.shape[0]==12+extra and x[k].shape[0]==c+extra and tuple(t.shape[1:])==tuple(x[k].shape[1:]),k
            if extra:assert torch.count_nonzero(t[-1])==0
            replace.append(k)
        else:
            assert t.shape==x[k].shape,k
            y[k]=x[k]
    assert len(replace)==13,replace
    m.load_state_dict(y,strict=True)
    record=dict(variant=v,source_parent_sha256=oldsha,source_parent_bytes=path.stat().st_size,
         tensors=len(y),reset=replace,parameters=sum(p.numel() for p in m.parameters()),
         trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
    assert {k for k,p in m.named_parameters() if not p.requires_grad}=={'decoder.up','decoder.reg_scale'}
    return cfg,m,record
def data():
    assert sha(TRAIN)==TRAIN_SHA
    d=json.loads(TRAIN.read_text())
    ims={x['id']:x for x in d['images']}
    gt={i:[] for i in ims}
    for v in d['annotations']:
        if v.get('iscrowd',0):continue
        assert 0<=v['category_id']<12
        gt[v['image_id']].append(v)
    assert len(ims)==1400
    ex=[]
    for i in sorted(ims):
        v=ims[i]; w,h=v['width'],v['height']
        t=[]
        for g in gt[i]:
            x,y,bw,bh=g['bbox']
            x0,x1=max(0.,x),min(w,x+bw);y0,y1=max(0.,y),min(h,y+bh)
            if x1>x0 and y1>y0:t.append((g['category_id'],(x0+x1)/2/w,(y0+y1)/2/h,(x1-x0)/w,(y1-y0)/h))
        assert t,('true empty training annotation',i)
        ex.append((v,t))
    return ex
def batch(torch, seq, dev, flip=()):
    import numpy as np
    from PIL import Image
    images=[];targets=[]
    for i,(v,gt) in enumerate(seq):
        with Image.open(RGB/v['file_name']) as s:
            s=s.convert('RGB')
        assert s.size==(v['width'],v['height'])
        f=bool(flip and flip[i])
        if f:s=s.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        images.append(np.asarray(s.resize((N,N),Image.Resampling.BILINEAR)))
        b=torch.tensor([x[1:] for x in gt],dtype=torch.float32)
        if f:b[:,0]=1-b[:,0]
        targets.append(dict(boxes=b.to(dev),labels=torch.tensor([x[0] for x in gt],device=dev),
                 image_id=torch.tensor([v['id']],device=dev),orig_size=torch.tensor(s.size,device=dev)))
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().float()/255.
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    return x.to(dev),targets
def fp32(t,torch):
    if torch.is_tensor(t):return t.float() if t.is_floating_point() else t
    if isinstance(t,dict):return {k:fp32(v,torch) for k,v in t.items()}
    if isinstance(t,list):return [fp32(x,torch) for x in t]
    if isinstance(t,tuple):return tuple(fp32(x,torch) for x in t)
    return t
def set_modes(m):
    import torch
    m.train()
    for mod in m.modules():
        if isinstance(mod,torch.nn.modules.batchnorm._BatchNorm):mod.eval()
def groups(m,v):
    from collections import defaultdict
    out=defaultdict(list)
    for name,p in m.named_parameters():
        if not p.requires_grad:continue
        lr=MODELS[v][3] if name.startswith('backbone.') else .0003 if name.startswith(HEADS) else .0001
        decay=.0001 if p.ndim>1 and not any(k in name.lower() for k in ('norm','bn','bias')) else 0.
        out[lr,decay].append(p)
    assert sum(len(q) for q in out.values())==sum(p.requires_grad for p in m.parameters())
    return [dict(params=ps,lr=rate,base_lr=rate,weight_decay=decay) for (rate,decay),ps in out.items()]

def train_micro(torch,m,criterion,data_rows,dev,flip,denom,validate=False):
    x,t=batch(torch,data_rows,dev,flip)
    with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'):
        y=m(x,t)
    assert y['pred_logits'].shape== (len(t),300,12) and y['dn_meta']['dn_num_group']>0
    if validate:
        for k in ('pred_logits','pred_boxes','pred_corners'):
            assert torch.isfinite(y[k]).all(),k
    with torch.autocast(dev,enabled=False):
        r=criterion(fp32(y,torch),t)
        loss=sum(r.values())
    assert loss.dtype==torch.float32 and torch.isfinite(loss)
    (loss/denom).backward()
    return float(loss.detach())
def exact_step(torch,m,criterion,opt,data_rows,dev,micro,flip=None,validate=False):
    opt.zero_grad(set_to_none=True)
    f=flip or [False]*len(data_rows)
    d=len(data_rows)//micro
    z=sum(train_micro(torch,m,criterion,data_rows[i:i+micro],dev,f[i:i+micro],d,validate)
          for i in range(0,len(data_rows),micro))/d
    gn=torch.nn.utils.clip_grad_norm_(m.parameters(),.1,error_if_nonfinite=True)
    if not gn>0:raise FloatingPointError('zero full-model gradient')
    opt.step()
    return z,float(gn)
def smoke(v):
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    cfg,m,r=make(torch,v,'cpu')
    import torch.optim
    set_modes(m)
    opt=torch.optim.AdamW(groups(m,v))
    dataset=data(); rows=dataset[:2]
    back=next(p for k,p in m.named_parameters() if k.startswith('backbone.') and p.ndim==4)
    old=back.detach().clone()
    loss,norm=exact_step(torch,m,cfg.criterion,opt,rows,'cpu',1,validate=True)
    assert not torch.equal(old,back.detach())
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(**r,loss=loss,grad_norm=norm,rows=[d['id'] for d,_ in rows],cuda_initialized=False)))
if __name__=='__main__':
    if sys.argv[1]=='cpu':smoke(sys.argv[2])
