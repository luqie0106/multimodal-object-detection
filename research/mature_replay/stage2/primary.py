"""Frozen A700 endpoint provenance and native H600 export; parent holds the shared GPU lock."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path.cwd()
JOB = Path(__file__).resolve().parent
R = ROOT/'runs/research'
A = R/'c3r-20261214a/A.json'
H = ROOT/'runs/data/mmd-r11-coco/val.json'
RFBASE = R/'r20-lgf-20261215a'
A_SHA = '69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
H_SHA = '0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
DENSE = R/'ecdet-dense-a700-20261216a-mosaiclog'
FA = R/'c3r-20261214a/fa'
RF1 = R/'rf2-a-to-f-20261216a/A'
SHA = {
 'DENSE':'679bc73b3321ecfae83248061151e60ccb7c31242761a00837bdb454336ccb13',
 'F_A':'4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748',
 'RF0':'debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0',
 'RF1':'7ee09fd79e1cad14e757381cf26b6caf204d7aa45aa6350005cd5fdd0faec702',
 'D_A':'00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6'}
CK = {'DENSE':DENSE/'final-native-ema.pth','F_A':FA/'final.pth','RF0':RFBASE/'R/last.ckpt',
      'RF1':RF1/'last.ckpt','D_A':RFBASE/'D/last.pth'}
CACHE_SHA = {
 'F_A':'2e76ec8d3921dbb2cc74e712e51bd972d8898f2de7ff2db27113c52bd7e10db8',
 'RF0':'e5393a451501aaacf4acf4ce30b30754190a8c8c2c09f607d45ac4356b4f37e8',
 'D_A':'ca7418ee8d1c2e59c4a8dfb9e50c19525ac8f9ce0b1c7702b7364ce8445f76df'}
CACHE = {'F_A':FA/'final_export/final_ema_h600_raw_top300.json','RF0':RFBASE/'R/H.json.gz','D_A':RFBASE/'D/H.json.gz'}

def read(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt') as f:
        return json.load(f)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):
            h.update(data)
    return h.hexdigest()

def check(name):
    assert sha(A)==A_SHA and sha(H)==H_SHA
    train={Path(i['file_name']).stem for i in read(A)['images']}
    images={int(i['id']):i for i in read(H)['images']}
    stems={Path(i['file_name']).stem for i in images.values()}
    assert len(train)==700 and len(images)==len(stems)==600 and not train&stems
    assert sha(CK[name])==SHA[name],CK[name]
    if name in ('F_A','DENSE'):
        t=read((FA if name=='F_A' else DENSE/'train')/'run_receipt.json')['attempts'][-1]
        assert t['data_contract']['train']['sha256']==A_SHA
        if name=='F_A':
            assert t['final_checkpoint_sha256']==SHA[name]
            assert read(FA/'final_export/final_ema_h600_score.json')['annotation_sha256']==H_SHA
        else:
            assert t['data_contract']['no_validation_during_training']
            assert t['data_contract']['B700_terminal_export_only']
            assert read(DENSE/'export.json')['native_ema_sha256']==SHA[name]
    elif name.startswith('RF'):
        d=CK[name].parent
        c=read(d/'effective_config.json')
        assert read(d/'complete.json')['sha']==SHA[name] and c['recipe']['train_sha']==A_SHA
        assert c['train']['seed']==int(name[-1]) and c['model']['resolution']==1024
        assert sha(Path(c['train']['dataset_dir'])/'train/_annotations.coco.json')==A_SHA
        assert sha(RFBASE/'rfdata/H/valid/_annotations.coco.json')==H_SHA
    else:
        d=CK[name].parent
        assert read(d/'complete.json')['sha']==SHA[name] and read(d/'complete.json')['epochs']==100
        assert str(A) in (d/'effective_config.yml').read_text()
    return images, stems

def publish(name, rows, stems, elapsed=0., reserved=None):
    assert set(rows)==stems and len(rows)==600
    count=sum(map(len,rows.values()))
    assert count>0 and all(0<=len(rs)<=300 for rs in rows.values())
    for rs in rows.values():
        if not all(len(r)==6 and int(r[0])==r[0] and 0<=int(r[0])<12
                   and all(math.isfinite(x) for x in r) and 0<=r[5]<=1 for r in rs):
            raise ValueError(f'{name}: invalid native row')
    out=JOB/'exports'/name; out.mkdir(parents=True,exist_ok=True)
    native=out/'native.json.gz'; ntmp=out/'native.json.gz.new'
    meta=out/'native.meta.json'; mtmp=out/'native.meta.json.new'
    if name in CACHE and CACHE[name].name.endswith('.gz'):
        shutil.copyfile(CACHE[name],ntmp)
        assert sha(ntmp)==CACHE_SHA[name]
    else:
        with ntmp.open('wb') as f, gzip.GzipFile(fileobj=f,mode='wb',filename='',mtime=0,compresslevel=1) as g:
            g.write(json.dumps(rows,separators=(',',':'),allow_nan=False).encode())
    precision = {'D_A':'FP32','RF0':'FP16 autocast','RF1':'FP16 autocast','DENSE':'BF16 autocast, FP32 post','F_A':'BF16 autocast, FP32 post'}[name]
    data=dict(endpoint=name,phase='H600',images=len(rows),rows=count,native_sha256=sha(ntmp),
              checkpoint=str(CK[name]),checkpoint_sha256=SHA[name],train_split='A700',train_image_overlap=0,
              train_ann_sha256=A_SHA,h600_ann_sha256=H_SHA,native_format='stem -> [[class,cx,cy,w,h,score],...]',
              row_order='native pre-NMS stable within stem',precision=precision,resize=[1024,1024],batch=1,
              historical_capture=str(CACHE[name]) if name in CACHE else None,
              historical_capture_sha256=CACHE_SHA.get(name),gpu_seconds_new=elapsed,cuda_reserved_new=reserved,
              stem_order_sha256=hashlib.sha256(('\n'.join(rows)+'\n').encode()).hexdigest(),
              H600_fit_or_selection_in_this_stage=False,Test1000_read=False)
    mtmp.write_text(json.dumps(data,indent=2)+'\n')
    ntmp.replace(native);mtmp.replace(meta)
    print(f'{name}: {len(rows)} images, {count} rows, {elapsed:.2f}s GPU pass, {data["native_sha256"]}',flush=True)

def dense(images, ck):
    import torch
    sys.path[:0]=[str(R/'c3r-20261214a/src')]
    import quality as q
    m=q.cfg()
    m.yaml_cfg['val_dataloader']['dataset']['ann_file']=str(H)
    m.yaml_cfg.pop('evaluator',None)
    model=m.model
    c=torch.load(ck,map_location='cpu',weights_only=False)
    assert c['ema']['updates']==17500 and c['last_epoch']==49 and c['B_only'] is True
    model.load_state_dict(c['ema']['module'],strict=True); del c
    post=m.postprocessor.eval().cuda();model.eval().cuda()
    result={}; started=time.monotonic()
    with torch.inference_mode():
        for x,t in m.val_dataloader:
            assert tuple(x.shape)==(1,3,1024,1024) and len(t)==1
            i=images[int(t[0]['image_id'].item())];w,h=i['width'],i['height']
            assert t[0]['orig_size'].tolist()==[w,h]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=model(x.cuda())
            p,b=y['pred_logits'].float(),y['pred_boxes'].float()
            assert p.shape==(1,300,12) and b.shape==(1,300,4)
            scores,flat=p.sigmoid().flatten(1).topk(300,dim=-1)
            v=post(dict(pred_logits=p,pred_boxes=b),torch.tensor([[w,h]],device='cuda',dtype=torch.float32))[0]
            assert torch.equal(v['labels'],flat[0]%12) and torch.equal(v['scores'],scores[0])
            s=Path(i['file_name']).stem; assert s not in result
            result[s]=q.native_to_rows(v,w,h)
    torch.cuda.synchronize()
    return result,time.monotonic()-started,torch.cuda.max_memory_reserved()

def rf1(images, ck):
    import torch
    from rfdetr.config import RFDETRMediumConfig,TrainConfig
    from rfdetr.training import RFDETRModelModule,RFDETRDataModule
    from r12_rf_export_recovery import convert_detections
    from types import SimpleNamespace
    cfg=read(ck.parent/'effective_config.json')
    mc=RFDETRMediumConfig(**cfg['model']); mc.pretrain_weights=None
    mod=RFDETRModelModule(mc,TrainConfig(**cfg['train']),load_encoder_weights=False)
    c=torch.load(ck,map_location='cpu',weights_only=False)
    assert c['epoch']==49 and c['rf_recipe']==cfg['recipe']
    ema=next(v['average_model_state_dict'] for v in c['callbacks'].values() if 'average_model_state_dict' in v)
    mod.model.load_state_dict({k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')},strict=True)
    mod.model.cuda().eval();del c,ema
    tcfg=TrainConfig(**dict(cfg['train'],dataset_dir=str(RFBASE/'rfdata/H')))
    d=RFDETRDataModule(mc,tcfg);d.setup('validate')
    result={}; started=time.monotonic()
    with torch.inference_mode():
        for x,t in d.val_dataloader():
            assert len(t)==1
            i=images[int(t[0]['image_id'])];s=Path(i['file_name']).stem; assert s not in result
            sizes=torch.stack([r['orig_size'] for r in t]).cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                raw=mod.model(x.to('cuda'));post=mod.postprocess(raw,sizes)[0]
            rows=convert_detections(SimpleNamespace(xyxy=post['boxes'].float().cpu().numpy(),
                confidence=post['scores'].float().cpu().numpy(),class_id=post['labels'].cpu().numpy()),i['width'],i['height'])
            result[s]=[[int(v.category),*map(float,v.xywh),float(v.confidence)] for v in rows]
    torch.cuda.synchronize()
    return result,time.monotonic()-started,torch.cuda.max_memory_reserved()

def main():
    sys.path.insert(0,str(ROOT))
    name=sys.argv[1]
    assert name in CK
    images,stems=check(name)
    if name in CACHE:
        assert sha(CACHE[name])==CACHE_SHA[name],CACHE[name]
        d=read(CACHE[name]); rows=d.get('rows',d)
        publish(name,rows,stems)
        return
    import torch
    torch.set_num_threads(2)
    t=time.monotonic()
    rows,elapsed,reserved=(dense if name=='DENSE' else rf1)(images,CK[name])
    print(f'{name} full invocation GPU path {time.monotonic()-t:.2f}s',flush=True)
    publish(name,rows,stems,elapsed,reserved)

if __name__=='__main__':
    main()

