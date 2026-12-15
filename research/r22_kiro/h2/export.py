"""Single guarded R28 Final100 sidecar only; not an AP phase."""
import time
T0=time.monotonic()
import sys
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from PIL import Image
from contract import *
sys.path.insert(0,str(ROOT))
# Restore the proven R20 D-export interpreter's import overlay (fold.py __main__).
sys.path.append(str(ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages'))
from r15_score import read
from r7_rtdetr import candidate_box
from e05_competition_eval import CLASSES
from r26_native import NativeCapture, distribution_stats
from r29_astra_infer import tensor

def verify_rows(old,new,features):
    a,b=np.asarray(old,float),np.asarray(new,float)
    stats=dict(archived_rows=len(a),exported_rows=len(b))
    if a.shape!=b.shape:
        return False,dict(**stats,reason='retained native row count differs')
    stats['ordered_class_differences']=int((a[:,0]!=b[:,0]).sum())
    # Comparison in archived normalized xyxy, not pixel or arbitrary IoU.
    def corners(x):
        cx,cy,w,h,t=x[:,1:6].T
        return np.stack((cx-w/2,cy-h/2,cx+w/2,cy+h/2,t),1)
    aa,bb=corners(a),corners(b)
    diff=abs(aa-bb)
    stats.update(max_coordinate_drift=float(diff[:,:4].max()),max_score_drift=float(diff[:,4].max()),
                 out_of_bound_rows=int((diff>TOL).any(1).sum()))
    if stats['ordered_class_differences'] or stats['out_of_bound_rows']:
        return False,dict(**stats,reason='same-ordinal class/corner/score identity failed')
    # Search only same-class rows inside the fixed score tolerance. No nearest-neighbor remap.
    n=len(a)
    order=np.argsort(a[:,-1]); sc=a[order,-1]
    st=np.searchsorted(sc,b[:,-1]-TOL,side='left')
    en=np.searchsorted(sc,b[:,-1]+TOL,side='right')
    for i in np.flatnonzero(en-st>1):
        j=order[st[i]:en[i]]
        j=j[(a[j,0]==b[i,0])&((abs(aa[j]-bb[i])<=TOL).all(1))&(j!=i)]
        if len(j) and (not np.all(a[j]==a[i]) or not np.all(features[j]==features[i])):
            return False,dict(**stats,reason='non-unique admissible archived candidate identity')
    return True,stats

def run(rec):
    from r15_deimv2 import runtime, verify_qkv_masks
    ckp=TRAIN/'last.pth'
    config=TRAIN/'effective_config.yml'
    assert sha(ckp)==CK_SHA and sha(config)==CFG_SHA and sha(ANN)==ANN_SHA
    old=read(BANKS[2]); assert sha(BANKS[2])==BANK_SHA[2]
    meta=read(R28/'report.json'); assert meta['candidate_sha256']==BANK_SHA[2]
    assert meta['checkpoint_epoch']==100 and meta['checkpoint_sha256']==CK_SHA and meta['loaded_ema_sha256']==EMA_SHA
    assert meta['classes']==list(CLASSES) and meta['images']==600
    stems=meta['image_stems']
    ann={Path(i['file_name']).stem:i for i in read(ANN)['images']}
    assert len(stems)==len(set(stems))==600 and set(stems)==set(old)==set(ann)
    runtime(meta['identity']['recipe'])
    from engine.core import YAMLConfig
    from engine.data.transforms import Compose
    cfg=YAMLConfig(str(config))
    ops=cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
    assert [v['type'] for v in ops]==['Resize','ConvertPILImage','Normalize'] and ops[0]['size']==[1024,1024]
    assert not cfg.yaml_cfg['DINOv3STAs']['weights_path'] and not cfg.yaml_cfg['HGNetv2']['pretrained']
    prep=Compose(ops)
    torch.set_num_threads(2)
    ck=torch.load(ckp,map_location='cpu',weights_only=False,mmap=True)
    assert ck['last_epoch']==99
    model=cfg.model
    ema=ck['ema']['module']
    model.load_state_dict(ema,strict=True)
    verify_qkv_masks(model.state_dict(),ema)
    fingerprint=hashlib.sha256()
    for k,v in model.state_dict().items():
        assert not v.is_floating_point() or v.dtype==torch.float32
        fingerprint.update(k.encode());fingerprint.update(v.contiguous().numpy().tobytes())
    assert fingerprint.hexdigest()==EMA_SHA
    del ema,ck
    post=cfg.postprocessor
    assert post.num_top_queries==300 and post.num_classes==12 and post.use_focal_loss and not post.remap_mscoco_category and not post.deploy_mode
    model=model.float().eval().cuda()
    torch.cuda.reset_peak_memory_stats()
    features={};times=[]
    with torch.inference_mode(),NativeCapture(model) as cap:
        for n,s in enumerate(stems,1):
            im=ann[s]
            with Image.open(ROOT/'datasets/Train2000/visible'/im['file_name']) as image:
                w,h=image.size
                assert (w,h)==(im['width'],im['height']) and [w,h]==meta['dimensions'][s]
                sample=tensor(prep,image.convert('RGB'),torch).cuda()
            raw=model(sample)
            assert raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4)
            p=post(raw, torch.tensor([[w,h]],device='cuda'))[0]
            scores,flat=raw['pred_logits'].sigmoid().flatten().topk(300)
            assert torch.equal(scores,p['scores']) and torch.equal(flat%12,p['labels'])
            keep=[];rows=[]
            for i,(c,(x1,y1,x2,y2),score) in enumerate(zip(p['labels'].tolist(),p['boxes'].tolist(),p['scores'].tolist())):
                b=candidate_box(c,(x1/w,y1/h,x2/w,y2/h),score)
                if b is not None:
                    keep.append(i);rows.append([b.category,*b.xywh,b.confidence])
            v=cap.value
            reg=model.decoder.reg_max
            dec=v['corners'][0].reshape(-1,4,reg+1)
            stats=distribution_stats(dec,v['refs'][0],v['support'],model.decoder.reg_scale.item())
            values=torch.cat([stats['std'],stats['entropy']],1)[flat[keep]//12].cpu()
            assert values.shape==(len(rows),8) and torch.isfinite(values).all() and (values>=0).all()
            ok,audit=verify_rows(old[s],rows,values.numpy())
            rec['max_coordinate_drift']=max(rec['max_coordinate_drift'],audit.get('max_coordinate_drift',0))
            rec['max_score_drift']=max(rec['max_score_drift'],audit.get('max_score_drift',0))
            rec.update(images_forwarded=n,images_verified=n-1,reg_max=reg,dec_eval_idx=model.decoder.eval_idx,
                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-T0)
            if not ok:
                rec.update(block=dict(stem=s,position=n,**audit))
                raise RuntimeError('Historical identity failed; stop before AP')
            features[s]=values
            rec['images_verified']=n
            times.append(time.monotonic())
            if n==12:
                projection=times[-1]-T0+1.2*(times[-1]-times[3])/8*(600-n)
                rec.update(probe_seconds=times[-1]-T0,projected_seconds=projection)
                report('probe.json',rec)
                print("H2 probe",rec,flush=True)
                if projection>=288:
                    raise RuntimeError('Probe estimates exhaust one-pass GPU cap')
    tmp=OUT/'XFinal-H-edge.tmp'; dst=OUT/'XFinal-H-edge.pt'
    torch.save(features,tmp);tmp.replace(dst)
    rec.update(passed=True,rows=sum(len(v) for v in features.values()),sidecar_sha=sha(dst),seconds=time.monotonic()-T0)
    print('H2 native sidecar',rec,flush=True)

if __name__=='__main__':
    rec=dict(source=src(),old_bank= BANK_SHA[-1],checkpoint=CK_SHA,config=CFG_SHA,loaded_ema=EMA_SHA,
             passed=False,images_forwarded=0,images_verified=0,max_coordinate_drift=0.,max_score_drift=0.)
    try:
        run(rec)
    except Exception as e:
        rec.update(error=f'{type(e).__name__}: {e}',seconds=time.monotonic()-T0)
        raise
    finally:
        report('export.json',rec)
