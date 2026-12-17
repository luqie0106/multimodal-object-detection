"""Collect native final decoder states, never ROI/pooling proxies."""
import hashlib,json,os,sys,time
from pathlib import Path
import torch
import numpy as np

ROOT=Path.cwd().resolve();JOB=Path(__file__).resolve().parents[1]
RR=ROOT/'runs/research'
R20=RR/'r20-lgf-20261215a'
C3=RR/'c3r-20261214a'
EC=RR/'ecdet_x_migration_20261209'
SRC_E=EC/'source-guarded-04/ecdetseg'
SRC_D=RR/'ir-bag-20261217a/T-h600/source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035'
SPLIT={'A':C3/'A.json','B':C3/'B.json','H':ROOT/'runs/data/mmd-r11-coco/val.json'}
STEMS=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
WEIGHTS={'D':(R20/'D/last.pth','00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6'),
 'E':(C3/'fa/final.pth','4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'),
 'R':(R20/'R/last.ckpt','debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0')}
ANN_SHA={'A':'69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665',
 'B':'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a',
 'H':'0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(p.read_text())


def seal(p,obj):
    tmp=p.with_suffix('.tmp')
    with tmp.open('xb') as f: torch.save(obj,f);f.flush();os.fsync(f.fileno())
    tmp.rename(p)


def splits():
    sc=read(STEMS)['scene_groups']; docs={}
    groups={}; keys={}
    for k,p in SPLIT.items():
        assert sha(p)==ANN_SHA[k],p
        docs[k]=read(p);keys[k]={Path(r['file_name']).stem for r in docs[k]['images']}
        groups[k]={sc[s] for s in keys[k]}
    assert not keys['A']&keys['B'] and not keys['A']&keys['H'] and not keys['B']&keys['H']
    assert not groups['A']&groups['B']
    raw={f:{r['id']:r for r in docs[f]['images']} for f in ('B','H')}
    for k,f in (('B','H'),('H','A')):
        raw[k]={r['id']:r for r in docs[k]['images'] if sc[Path(r['file_name']).stem] not in groups[f]}
    assert [len(raw[k]) for k in ('B','H')]==[243,371]
    return docs,raw


class FinalQuery:
    def __init__(self,module,rf=False):
        self.rf=rf;self.seen=[];self.module=module;self.handle=None
    def attach(self):
        self.handle=self.module.register_forward_hook(self.capture)
    def capture(self,_mod,args,value):
        self.seen.append((args[0].detach(),value.detach()))
    def get(self,raw):
        assert len(self.seen)==1
        h,c=self.seen.pop()
        if self.rf and h.ndim==4:h,c=h[-1],c[-1]
        assert h.ndim==3 and h.shape[:2]==raw['pred_boxes'].shape[:2]
        if self.rf: assert torch.equal(c,raw['pred_logits'])
        else:
            # Native EC/DEIM applies LQE on class-head logits; indices still refer to this tensor.
            assert c.shape==raw['pred_logits'].shape
        return h[0]


def gather(raw,out,feats,wh,post,kind):
    rf=kind=='R'
    from r7_rtdetr import candidate_box
    W,H=wh;log=raw['pred_logits']
    if rf:
        score,lab,qi=post._select_topk(log)
    else:
        score,flat=log.sigmoid().flatten(1).topk(300,dim=-1)
        lab,qi=flat%log.shape[-1],flat//log.shape[-1]
    assert torch.equal(score[0],out['scores']) and torch.equal(lab[0],out['labels']) and score.shape==(1,300)
    # Native conversion uses source image WH, RF source resize/post uses HW.
    box_gathered=raw['pred_boxes'].float().gather(1,qi[...,None].expand(1,300,4))[0]
    cx,cy,w,h=box_gathered.T
    check=torch.stack((cx-w/2,cy-h/2,cx+w/2,cy+h/2),dim=-1)*log.new_tensor([W,H,W,H],dtype=torch.float32)
    limit=check.new_tensor([W,H,W,H])
    gt=out['boxes'].float()
    # RF postprocessor can clip; DEIM/EC return before historical endpoint clipping.
    error=float(torch.minimum((gt-check).abs().amax(),(gt-torch.minimum(check.clamp_min(0),limit)).abs().amax()))
    # FP16 RF box conversion arithmetic precedes float32 export; compare in native dtype first.
    if error>.001:
        from torchvision.ops import box_convert
        native=box_convert(raw['pred_boxes'],in_fmt='cxcywh',out_fmt='xyxy').gather(1,qi[...,None].expand(1,300,4))[0]
        native=(native.float()*limit)
        assert torch.allclose(gt,native,atol=.001,rtol=0) or torch.allclose(gt,torch.minimum(native.clamp_min(0),limit),atol=.001,rtol=0),error
    boxes=[]; chosen=[]
    for i,(score0,label,(a,b,c,d)) in enumerate(zip(out['scores'].float().tolist(),out['labels'].tolist(),gt.tolist())):
        if rf and label==12:continue
        row=candidate_box(label,(a/W,b/H,c/W,d/H),score0)
        if row is None:continue
        if kind=='D':
            canon=row.xywh
        else:
            a,c=max(0.,min(W,a)),max(0.,min(W,c))
            b,d=max(0.,min(H,b)),max(0.,min(H,d))
            canon=((a+c)/(2*W),(b+d)/(2*H),(c-a)/W,(d-b)/H)
        boxes.append([label,*canon,score0]);chosen.append(i)
    ids=qi[0,chosen]
    f=feats[ids].float()
    assert len(boxes)==len(f) and len(boxes)>0 and torch.isfinite(f).all()
    det_logits=log[0,ids].float()
    cls=lab[0,chosen]
    assert torch.unique(ids*log.shape[-1]+cls).numel()==len(ids)
    return dict(rows=torch.tensor(boxes,dtype=torch.float64),query_id=ids.cpu(),native_feature=f.cpu().half(),native_logits=det_logits.cpu().half(),geometry_check_max_px=error)


def loader(kind, split, ids, device):
    sys.path.insert(0,str(ROOT))
    weight,h=WEIGHTS[kind];assert sha(weight)==h
    ck=torch.load(weight,map_location='cpu',weights_only=False,mmap=True)
    if kind=='R':
        sys.path.insert(0,str(RR/'rf_medium_lowenc_20261211'))
        from rfdetr.config import RFDETRMediumConfig,TrainConfig
        from rfdetr.training import RFDETRModelModule,RFDETRDataModule
        y=read(R20/'R/effective_config.json')
        mc=RFDETRMediumConfig(**y['model']);mc.pretrain_weights=None
        assert mc.num_select==300 and mc.resolution==1024 and ck['epoch']==49
        kwargs=dict(y['train'],dataset_dir=str(R20/'rfdata'/split),num_workers=0,eval_batch_size=1)
        tc=TrainConfig(**kwargs)
        mod=RFDETRModelModule(mc,tc,load_encoder_weights=False)
        ema=next(v['average_model_state_dict'] for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
        model=mod.model;model.load_state_dict({k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')},strict=True)
        post=mod.postprocess
        dm=RFDETRDataModule(mc,tc);dm.setup('validate');native=dm.val_dataloader()
        cap=FinalQuery(model.class_embed,True)
    else:
        sys.path.insert(0,str(SRC_D if kind=='D' else SRC_E))
        if kind=='D':
            from research.rpsb.preflight import install_unused_evaluator_alias
            install_unused_evaluator_alias(JOB)
            import r12_deim_transforms
            r12_deim_transforms.install()
        from engine.core import YAMLConfig
        cfg_path=R20/'D/effective_config.yml' if kind=='D' else C3/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
        cfg=YAMLConfig(str(cfg_path),device=device,resume=None,tuning=None)
        d=cfg.yaml_cfg['val_dataloader'];d['dataset']['ann_file']=str(SPLIT[split]);d['num_workers']=0
        native=cfg.val_dataloader
        model=cfg.model;model.load_state_dict(ck['ema']['module'],strict=True)
        assert (ck['last_epoch'],ck['ema']['updates'])==((99,4400) if kind=='D' else (49,17500))
        post=cfg.postprocessor.eval().to(device)
        idx=model.decoder.decoder.eval_idx
        cap=FinalQuery(model.decoder.dec_score_head[idx])
    del ck
    ix={int(x):i for i,x in enumerate(native.dataset.ids)}
    assert set(ids)<=ix.keys()
    sub=torch.utils.data.Subset(native.dataset,[ix[k] for k in ids])
    dl=torch.utils.data.DataLoader(sub,batch_size=1,num_workers=0,collate_fn=native.collate_fn)
    return model.requires_grad_(False).eval().to(device),post,cap,dl


def forward(kind,split,smoke=False):
    t=time.monotonic();c=time.process_time()
    dev='cpu' if smoke else 'cuda'
    if smoke:assert os.environ['CUDA_VISIBLE_DEVICES']==''
    else:
        import fcntl
        assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
        lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
        fd=int(os.environ['MMD_GPU_LOCK_FD']);assert os.path.samestat(os.fstat(fd),os.stat(lock))
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=float(os.environ['MMD_NRF_DEADLINE']);assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    docs,sub=splits();frames=sub[split]
    ids=sorted(frames)[:1 if smoke else None]; data={}
    model,post,cap,dl=loader(kind,split,ids,dev)
    with torch.inference_mode():
        for i,(x,tgt) in enumerate(dl,1):
            frame=frames[int(tgt[0]['image_id'])];W=frame['width'];H=frame['height']; stem=Path(frame['file_name']).stem
            assert tuple(tgt[0]['orig_size'].tolist())==((H,W) if kind=='R' else (W,H))
            x=x.to(dev)
            use_amp=not smoke and kind!='D'
            with torch.autocast(dev,enabled=use_amp,dtype=torch.float16 if kind=='R' else torch.bfloat16):
                if smoke:
                    original=model(x)
                    cap.attach()
                elif i==1:cap.attach()
                raw=model(x);f=cap.get(raw)
                if smoke:assert torch.equal(original['pred_logits'],raw['pred_logits']) and torch.equal(original['pred_boxes'],raw['pred_boxes'])
                z=raw if kind in 'RD' else {k:v.float() for k,v in raw.items() if k in ('pred_logits','pred_boxes')}
                sz=torch.tensor([tuple(tgt[0]['orig_size'].tolist())],device=dev)
                out=post(z,sz)[0]
                data[stem]=gather(z,out,f,(W,H),post,kind)
            if not smoke:
                assert torch.cuda.max_memory_reserved()<=4<<30 and time.monotonic()+2<deadline
                if i==8:i8=time.monotonic()
                if i==32:
                    estimate=(time.monotonic()-i8)*1.2*(len(ids)-i)/24+12
                    print('GPU admission',kind,split,i,estimate,torch.cuda.max_memory_reserved(),flush=True)
                    assert time.monotonic()+estimate<deadline
    assert len(data)==len(ids)
    dest=JOB/(('smoke-' if smoke else 'features-')+kind+split+'.pt')
    seal(dest,data)
    print(json.dumps(dict(kind=kind,split=split,images=len(data),rows=sum(len(x['rows']) for x in data.values()),
          dims=data[next(iter(data))]['native_feature'].shape[1],weights=WEIGHTS[kind][1],sha256=sha(dest),
          cpu_s=time.process_time()-c,wall_s=time.monotonic()-t)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    forward(sys.argv[1],sys.argv[2],sys.argv[3:] == ['smoke'])
