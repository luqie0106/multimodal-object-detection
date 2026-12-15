"""Collect exactly one XFinal native same-row sidecar. No detector bank replacement."""
import time
T0=time.monotonic()
import sys
from pathlib import Path
import hashlib
import numpy as np
import torch
from PIL import Image
from prod_contract import *
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'h2'),str(ROOT)]
from export import verify_rows  # h2/export.py, the previously admitted identity test
from contract import CK_SHA,CFG_SHA,EMA_SHA,TRAIN,R28
from r15_score import read as read_gz
from r7_rtdetr import candidate_box
from e05_competition_eval import CLASSES
from r26_native import NativeCapture,distribution_stats
from r29_astra_infer import tensor

def run(rec):
    adm=read(OUT/'anchor_admission.json')
    assert adm['passed'] and adm['source']==os.environ['H3P_SOURCE'] and adm['state_sha']==sha(STATE)
    assert sha(XBANK)==X_SHA and sha(ID)==IDENT
    cf=TRAIN/'effective_config.yml';ckp=TRAIN/'last.pth'
    assert sha(cf)==CFG_SHA and sha(ckp)==CK_SHA
    meta=read(R28/'report.json')
    assert meta['checkpoint_sha256']==CK_SHA and meta['loaded_ema_sha256']==EMA_SHA and meta['classes']==list(CLASSES)
    r32=read(XDIR/'report.json')
    assert r32['candidate_sha256']==X_SHA and r32['checkpoint_sha256']==CK_SHA and r32['test_identity_sha256']==IDENT and r32['precision']=='FP32' and r32['images']==1000
    ident=read(ID);ids=ident['official_visible_ids']; stems=[Path(f).stem for f in ids]
    dims=read(ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json')['dimensions']
    old=read_gz(XBANK);assert set(stems)==set(old)==set(dims) and len(stems)==1000
    sys.path.append(str(ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages'))
    from r15_deimv2 import runtime,verify_qkv_masks
    runtime(meta['identity']['recipe'])
    from engine.core import YAMLConfig
    from engine.data.transforms import Compose
    cfg=YAMLConfig(str(cf))
    ops=cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
    assert [v['type'] for v in ops]==['Resize','ConvertPILImage','Normalize'] and ops[0]['size']==[1024,1024]
    assert not cfg.yaml_cfg['DINOv3STAs']['weights_path'] and not cfg.yaml_cfg['HGNetv2']['pretrained']
    prep=Compose(ops)
    torch.set_num_threads(2)
    ck=torch.load(ckp,map_location='cpu',weights_only=False,mmap=True)
    assert ck['last_epoch']==99
    model=cfg.model
    ema=ck['ema']['module'];model.load_state_dict(ema,strict=True);verify_qkv_masks(model.state_dict(),ema)
    hh=hashlib.sha256()
    for k,v in model.state_dict().items():
        assert not v.is_floating_point() or v.dtype==torch.float32
        hh.update(k.encode());hh.update(v.contiguous().numpy().tobytes())
    assert hh.hexdigest()==EMA_SHA
    del ck,ema
    post=cfg.postprocessor
    assert post.num_top_queries==300 and post.num_classes==12 and post.use_focal_loss and not post.remap_mscoco_category and not post.deploy_mode
    model=model.float().eval().cuda();torch.cuda.reset_peak_memory_stats()
    visible=(ROOT/'datasets/Test1000/visible').resolve(strict=True)
    assert len(stems)==len(set(stems)) and all(len(Path(fn).parts)==2 and Path(fn).parts[0]=='visible' and Path(fn).name==Path(fn).parts[1] and Path(fn).suffix.lower() in ('.jpg','.jpeg','.png') for fn in ids)
    edge={};times=[]
    with torch.inference_mode(),NativeCapture(model) as cap:
        for j,(fn,s) in enumerate(zip(ids,stems),1):
            ip=(ROOT/'datasets/Test1000'/fn).resolve(strict=True)
            assert ip.parent==visible and ip.stem==s,(s,fn)
            assert ip.stat().st_size==ident['files'][fn]['bytes'] and sha(ip)==ident['files'][fn]['sha256']
            with Image.open(ip) as im:
                w,h=im.size;assert [w,h]==dims[s]
                x=tensor(prep,im.convert('RGB'),torch).cuda()
            raw=model(x)
            assert raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4)
            p=post(raw,torch.tensor([[w,h]],device='cuda'))[0]
            sc,flat=raw['pred_logits'].sigmoid().flatten().topk(300)
            assert torch.equal(sc,p['scores']) and torch.equal(flat%12,p['labels'])
            keep=[];rows=[]
            for i,(l,(x1,y1,x2,y2),v) in enumerate(zip(p['labels'].tolist(),p['boxes'].tolist(),p['scores'].tolist())):
                b=candidate_box(l,(x1/w,y1/h,x2/w,y2/h),v)
                if b is not None:keep.append(i);rows.append([b.category,*b.xywh,b.confidence])
            a=cap.value; reg=model.decoder.reg_max
            z=distribution_stats(a['corners'][0].reshape(-1,4,reg+1),a['refs'][0],a['support'],model.decoder.reg_scale.item())
            vals=torch.cat([z['std'],z['entropy']],1)[flat[keep]//12].cpu()
            assert vals.shape==(len(rows),8) and torch.isfinite(vals).all() and (vals>=0).all()
            ok,v=verify_rows(old[s],rows,vals.numpy())
            rec.update(images_forwarded=j,images_verified=j-1,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed_seconds=time.monotonic()-T0,
                       max_xy=max(rec['max_xy'],v.get('max_coordinate_drift',0.)),
                       max_score=max(rec['max_score'],v.get('max_score_drift',0.)),reg_max=reg,eval_idx=model.decoder.eval_idx)
            assert ok,(s,v)
            edge[s]=vals;rec['images_verified']=j
            times.append(time.monotonic())
            if j==12:
                projection=times[-1]-T0+1.2*(times[-1]-times[3])/8*(1000-j)
                rec.update(probe_seconds=times[-1]-T0,projected_seconds=projection)
                save('export-probe.json',rec)
                print('XFinal probe',rec,flush=True)
                assert projection<470
    tmp=XEDGE.with_suffix('.tmp');torch.save(edge,tmp);tmp.replace(XEDGE)
    rec.update(passed=True,sidecar_sha=sha(XEDGE),edges=sum(len(v) for v in edge.values()),elapsed_seconds=time.monotonic()-T0)
    print('XFinal sidecar',rec,flush=True)

if __name__=='__main__':
    rec=dict(**gate(),deployment_patch=os.environ.get('H3P_GPU_PATCH'),passed=False,images_forwarded=0,images_verified=0,max_xy=0.,max_score=0.,
             label_reads=False,sha_XFinal=sha(XBANK),checkpoint_sha=CK_SHA)
    try:run(rec)
    except Exception as e:
        rec['error']=f'{type(e).__name__}: {e}'
        raise
    finally:save('export.json',rec)
