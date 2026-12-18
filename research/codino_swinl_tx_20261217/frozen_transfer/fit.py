"""Real Co-DINO Swin-L path from Kiro's pinned proposal through torch 2.7 backend."""
import sys,os,json,math,time,hashlib,contextlib,functools,random,gc
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/home/luqie/projects/mmd')
SOURCE=HERE/'mmdetection'
UPSTREAM='44ebd17b145c2372c4b700bfb9cb20dbd28ab64a'
KIRO='fce71186a6bb106fccdd7c41be51dd7e9d200124'
ANN=ROOT/'runs/data/mmd-r11-coco/train.json'
ANN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
RGB=ROOT/'datasets/Train2000/visible'
WEIGHT=ROOT/'weights/pretrained/codino/co_dino_5scale_swin_large_16e_o365tococo-614254c9.pth'
W_BYTES=946099183
W_PREFIX='614254c9'
REF='Sentinel_598bb9e48f5481919e32c071cc62e688'
RECOVERY='Sentinel_cc8cbef12b48819191e2434ff00bd155'
RESUME='Sentinel_cc8cbef12b48819191e2434ff00bd155'
C=12
S=46
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,data):
    p=Path(p)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    t.replace(p)
def deps():
    sys.path[:0]=[str(HERE/'py'),str(SOURCE)]
    from ops_bridge import install
    install()
    from mmengine.config import Config
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    c=Config.fromfile(str(SOURCE/'projects/CO-DETR/configs/codino/co_dino_5scale_swin_l_16xb1_16e_o365tococo.py'))
    c.model.backbone.init_cfg=None
    c.model.backbone.with_cp=True
    c.model.query_head.num_classes=C
    c.model.roi_head[0].bbox_head.num_classes=C
    c.model.bbox_head[0].num_classes=C
    assert c.model.query_head.transformer.encoder.with_cp==6 and c.model.query_head.dn_cfg.group_cfg.num_dn_queries==500
    c.model.with_pos_coord=True
    return c
def init(torch,c,expected=None):
    from mmdet.registry import MODELS
    model=MODELS.build(c.model)
    from mmengine.logging import MMLogger
    MMLogger.get_current_instance().setLevel('WARNING')
    model.init_weights()
    assert len(model.roi_head)==len(model.bbox_head)==1 and model.with_pos_coord
    assert WEIGHT.stat().st_size==W_BYTES
    digest=sha(WEIGHT)
    assert digest.startswith(W_PREFIX) and (expected is None or digest==expected)
    kw=dict(map_location='cpu',weights_only=True)
    try:
        raw=torch.load(WEIGHT,**kw,mmap=True)
    except RuntimeError as e:
        if 'mmap' not in str(e):raise
        raw=torch.load(WEIGHT,**kw)
    raw=raw.get('state_dict',raw)
    assert all(torch.is_tensor(t) for t in raw.values())
    state=model.state_dict()
    def allowed(k):
        return (k.startswith('query_head.cls_branches.') or
                '.atss_cls.' in k or '.fc_cls.' in k or '.fc_reg.' in k or
                k.endswith('label_embedding.weight') or '.dn_embedding.' in k)
    reset=[];loaded=0
    for k,t in state.items():
        if k in raw and raw[k].shape==t.shape:
            state[k]=raw[k];loaded+=1
        elif allowed(k):reset.append(k)
        else:raise ValueError(('unapproved state mismatch',k,
                  tuple(t.shape),tuple(raw[k].shape) if k in raw else None))
    extra=sorted(set(raw)-set(state))
    assert all(allowed(k) for k in extra),extra
    assert loaded>=668 and {'backbone','neck','query_head','roi_head','rpn_head','bbox_head'}<={k.split('.')[0] for k in raw}
    assert any('label_embedding' in k for k in reset) and len(reset)<=24
    model.load_state_dict(state,strict=True)
    del raw,state
    return model,dict(weights_sha256=digest,weights_size=W_BYTES,tensors_loaded=loaded,reset=reset,extra=extra,
           trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
def make_fp32(x,torch):
    if torch.is_tensor(x):return x.float() if x.is_floating_point() else x
    if isinstance(x,(tuple,list)):return type(x)(make_fp32(i,torch) for i in x)
    if isinstance(x,dict):return type(x)({k:make_fp32(v,torch) for k,v in x.items()})
    return x
def safe_loss(model,torch,dev):
    patches=[]
    def wrap(fn):
        @functools.wraps(fn)
        def fixed(*a,**kw):
            with torch.autocast(dev,enabled=False):
                return fn(*make_fp32(a,torch),**make_fp32(kw,torch))
        return fixed
    for n,m in model.named_modules():
        for name in ('loss_by_feat','loss_aux_by_feat','loss_and_target'):
            fn=getattr(m,name,None)
            if callable(fn):
                setattr(m,name,wrap(fn))
                patches.append(n+'.'+name)
    assert any('bbox_head' in k for k in patches) and any('query_head' in k for k in patches)
    return patches
def annotation():
    assert sha(ANN)==ANN_SHA
    d=json.loads(ANN.read_text())
    ims={p['id']:p for p in d['images']}
    labs={i:[] for i in ims}
    for k in d['annotations']:
        if k.get('iscrowd',0):continue
        x,y,w,h=k['bbox']
        v=ims[k['image_id']]
        xyxy=[max(0.,x),max(0.,y),min(v['width'],x+w),min(v['height'],y+h)]
        if xyxy[0]<xyxy[2] and xyxy[1]<xyxy[3]:
            assert 0<=k['category_id']<C
            labs[k['image_id']].append((xyxy,k['category_id']))
    assert len(ims)==1400 and all(labs.values())
    return [(ims[i],labs[i]) for i in sorted(ims)]
def raw_batch(r,flip=False):
    import cv2,numpy as np,torch
    v,y=r; ow,oh=v['width'],v['height']
    im=cv2.imread(str(RGB/v['file_name']),cv2.IMREAD_COLOR)
    assert im is not None and tuple(im.shape)==(oh,ow,3)
    ratio=math.sqrt((1024*1024)/(ow*oh))
    w,h=max(1,round(ow*ratio)),max(1,round(oh*ratio))
    im=cv2.resize(im,(w,h),interpolation=cv2.INTER_LINEAR)
    b=np.array([p[0] for p in y],dtype=np.float32);b*=np.array([w/ow,h/oh,w/ow,h/oh],dtype=np.float32)
    if flip:
        im=im[:,::-1,:].copy()
        b[:,[0,2]]=w-b[:,[2,0]]
    meta=dict(img_id=v['id'],img_shape=(h,w),ori_shape=(oh,ow),scale_factor=(w/ow,h/oh),
              flip=flip,flip_direction='horizontal' if flip else None)
    return torch.from_numpy(im.transpose(2,0,1).copy()),torch.from_numpy(b),torch.tensor([p[1] for p in y]),meta
def native_pack(m,raw,pin=False):
    import torch
    from mmengine.structures import InstanceData
    from mmdet.structures import DetDataSample
    x,b,l,meta=raw
    assert x.numel()+b.numel()*4+l.numel()*8<=4*(1<<20)
    if pin:
        # Only this consumed sample is pinned; workers prefetch pageable CPU
        # samples. Synchronization between microbatches prevents GPU buffering.
        assert x.device.type=='cpu' and m.data_preprocessor.device.type=='cuda'
        x,b,l=(t.pin_memory() for t in (x,b,l))
        assert all(t.is_pinned() for t in (x,b,l))
    assert m.data_preprocessor._non_blocking is pin
    d=DetDataSample(metainfo=meta)
    d.gt_instances=InstanceData(bboxes=b,labels=l)
    d.ignored_instances=InstanceData(bboxes=torch.zeros((0,4)),labels=torch.empty(0,dtype=torch.int64))
    pack=m.data_preprocessor(dict(inputs=[x],data_samples=[d]),training=True)
    ph,pw=pack['inputs'].shape[2:]
    assert 1024**2-2048<=ph*pw<=1130*1024
    return pack
def batch(m,r,dev,flip=False):
    return native_pack(m,raw_batch(r,flip),pin=False)

def loss_parts(m,pack,torch,dev,coverage=True,amp_cpu_fixture=False):
    assert not amp_cpu_fixture or dev=='cpu'
    with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda' or amp_cpu_fixture):
        raw=m(pack['inputs'],pack['data_samples'],mode='loss')
    assert raw and 'loss_cls' in raw and 'dn_loss_cls' in raw
    assert all(any(s in k for k in raw) for s in ('rpn','loss_cls0','loss_cls1','loss_cls_aux'))
    losses={}
    for k,val in raw.items():
        if 'loss' not in k:continue
        vs=val if isinstance(val,list) else [val]
        if not all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in vs):
            raise FloatingPointError(('non-finite or non-FP32 CoDINO head loss',k,[str(t.dtype) for t in vs]))
        losses[k]=sum(t.mean() for t in vs)
    return sum(losses.values()),losses
def groups(model):
    a={0:[],1:[]}
    for n,p in model.named_parameters():
        if p.requires_grad:a[int(not n.startswith('backbone.'))].append(p)
    return [(a[0],1e-5),(a[1],1e-4)]
class CPUStateAdamW:
    """Exact AdamW CPU mirrors, no 8-bit approximation or detached gradient.
    GPU gradient copies occur at the accumulated update boundary only.
    """
    def __init__(self, pairs,torch,lr_factor):
        self.t=torch
        self.pg=[]
        self.mirror=[]
        for gpu,lr in pairs:
            ps=[torch.nn.Parameter(p.detach().to('cpu',copy=True),requires_grad=True) for p in gpu]
            self.mirror.extend(zip(gpu,ps))
            self.pg.append(dict(params=ps,lr=lr*lr_factor,weight_decay=.0001))
        self.opt=torch.optim.AdamW(self.pg,betas=(.9,.999),foreach=False)
    @property
    def state_bytes(self):
        return sum(t.numel()*t.element_size() for d in self.opt.state.values()
                   for t in d.values() if self.t.is_tensor(t))
    def step(self):
        self.opt.zero_grad(set_to_none=True)
        for p,q in self.mirror:q.grad=p.grad.detach().to('cpu',copy=True) if p.grad is not None else None
        self.opt.step()
        with self.t.no_grad():
            for p,q in self.mirror:p.copy_(q)
        self.opt.zero_grad(set_to_none=True)
def cpu():
    import torch, cv2
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.manual_seed(S)
    cfg=deps()
    m,r=init(torch,cfg)
    m.train()
    fixes=safe_loss(m,torch,'cpu')
    from ops_bridge import CALLS
    d=annotation()
    target=next(x for x in d if x[0]['width']==1920 and x[0]['height']==1080)
    p=batch(m,target,'cpu')
    # Weight-loaded, full labeled CPU forward; no useless CPU fine-tuning at
    # 14.8 GB. Actual all-trainable gradients are verified on the GPU admission.
    with torch.no_grad():
        p0=time.monotonic()
        value,s=loss_parts(m,p,torch,'cpu')
    assert all(CALLS[k]>0 for k in ('msda','nms','roi_align'))
    print(json.dumps(dict(**r,source=UPSTREAM,kiro=KIRO,loss=float(value),heads={k:float(v) for k,v in s.items()},
        fp32_functions=fixes,shape=list(p['inputs'].shape),image_id=target[0]['id'],operators=dict(CALLS),
        full_loss_forward_seconds=time.monotonic()-p0,cuda_initialized=torch.cuda.is_initialized()),allow_nan=False))
    assert not torch.cuda.is_initialized()
if __name__=='__main__':
    assert sys.argv[1:]==['cpu']
    cpu()
