#!/usr/bin/env python3
"""Approved V2 A/H native query export; a separate process for each source."""
import argparse
import contextlib
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path.cwd().resolve()
RR = ROOT/'runs/research'
TOP_A = RR/'c3r-20261214a'
R20 = RR/'r20-lgf-20261215a'
NRF = RR/'nrf-20261217a/src/extract.py'
R28 = ROOT/'runs/rgbdt/mmd-r28-x-1024-cpu3'
R28_LOG = ROOT/'runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final'
IRX = RR/'irx-r12-20261213a'
IRX_TOOLS = IRX/'source/research/ecdet_long_20261211'
R12 = ROOT/'runs/rgbdt/mmd-r12-rf-M-1024-b2-a8-20261127-221714-train'
R12_LOG = ROOT/'runs/val/mmd-r12-rf-native/job-20261128-210723/result'
RGB = ROOT/'datasets/Train2000/visible'
ANN = {'A':(TOP_A/'A.json','69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'),
       'H':(ROOT/'runs/data/mmd-r11-coco/val.json','0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d')}
W = {
 ('A','D'):(R20/'D/last.pth','00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6'),
 ('A','E'):(TOP_A/'fa/final.pth','4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'),
 ('A','R'):(R20/'R/last.ckpt','debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0'),
 ('H','D'):(R28/'last.pth','592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff'),
 ('H','E'):(IRX/'train/final.pth','1eb8c4543b8855915ea87bd4a901809acdcffc7fb95d0d6aa43d67ccb6ebb826'),
 ('H','R'):(R12/'last.ckpt','ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896')
}
OLDS = {
 ('A','D'):(R20/'D/A.json.gz','9aabad50e3f3d1143656a8cb4cc65b4af9d8eb670bf5013918514154fe637426'),
 ('A','R'):(R20/'R/A.json.gz','3cb9782a38582d53d7c05aa5d031a4ed5522193c6d964e8773225b868c7b7598'),
 ('A','E'):(RR/'r19-lf-e0-20261215a/inputs/A.json','3dfb41a913a1af941883112e6b0614a759f41bdd54c7e3cad455ad14cb11ee63'),
 ('H','D'):(R28_LOG/'candidates.json.gz','130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3'),
 ('H','E'):(IRX/'train/final_export/final_ema_h600_raw_top300.json','537443f994342e54f44e391e373c24bfd90bcdfe6d3e97ae30b917d902202fec'),
 ('H','R'):(R12_LOG/'candidates.json.gz','afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895')
}
CFG = {
 ('A','D'):(R20/'D/effective_config.yml','60f304d76decbe2a00541450274c9d7096f8853889b9976dd576d65c945e7a90'),
 ('A','E'):(TOP_A/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml','463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0'),
 ('A','R'):(R20/'R/effective_config.json','9c057d9dafb72079de38bc78a6feeb76e027e39b4f83e85a3b554a4a343d961a'),
 ('H','D'):(R28/'effective_config.yml','da853b70c7d279c54cb8952d509d1e89c793429b1e2dbd4b35bd011de0a48abd'),
 ('H','E'):(RR/'ecdet_x_migration_20261209/config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml','463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0'),
 ('H','R'):(R12/'r12_config.json','e521b26fa401efd0075f073dc7ece1bb0dd51700bdc2475734f0952295523b7c')
}
RF_STATE='c304d84af866f949c78089fbfb315b4f538b315b10db51c1c7d8df49b8850ab5'
DEIM_STATE='10e3574912bb267dd53327aa7e9599a564b78d7ac31f3ee33b08f41d17f8425c'
DEIM_RECEIPT=R28_LOG/'report.json'
RF_RECEIPT=R12_LOG/'report.json'
CAP_SHA='fb1784bcad383789fa190e5774bcfda89232d7d12fce75c91adf1a3c064556f5'
EC_READER=RR/'astra-dense1400-20261217a/ecdet_adapter.py'
E_SRC=RR/'ecdet_x_migration_20261209/source-guarded-04/ecdetseg'
RF_DATA=ROOT/'runs/data/mmd-r12-rf'
SOURCE_SLOTS={'D':'XFinal','E':'ECDet','R':'RF-native-Final'}

def sha(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2<<20),b''):h.update(b)
        return h.hexdigest()

def check(pin):
    p,h=pin
    if sha(p)!=h: raise RuntimeError('Frozen identity mismatch: '+str(p))
    return p

def read(path):
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf-8-sig') as f: return json.load(f)

def atomic_json(path,x):
    temp=path.with_name(path.name+'.part')
    with temp.open('x') as f:
        json.dump(x,f,allow_nan=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.rename(path)

def import_path(name,path):
    if name in sys.modules: return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m)
    return m

def fingerprint(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def anno(split):
    p=check(ANN[split]); x=read(p)['images']
    assert len(x)==len({v['id'] for v in x})==len({Path(v['file_name']).stem for v in x})==(700 if split=='A' else 600)
    return {int(y['id']):y for y in x}

def choose_loader(split,kind,frames,dev,out,ext):
    import torch
    p,h=W[split,kind]; config=check(CFG[split,kind])
    if split=='A':
        # Loader validates the checkpoint SHA and official state before load.
        ext.JOB=out
        return ext.loader(kind,'A',sorted(frames),dev)
    check((p,h))
    if kind=='D':
        sys.path.append(str(ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages'))
        from r15_deimv2 import runtime,verify_qkv_masks
        meta=read(DEIM_RECEIPT)
        assert meta['checkpoint_epoch']==100 and meta['checkpoint_sha256']==h
        assert meta['loaded_ema_sha256']==DEIM_STATE and meta['candidate_sha256']==OLDS['H','D'][1]
        runtime(meta['identity']['recipe'])
        from engine.core import YAMLConfig
        from engine.data.transforms import Compose
        from r29_astra_infer import tensor
        from PIL import Image
        cfg=YAMLConfig(str(config))
        ops=cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
        assert [x['type'] for x in ops]==['Resize','ConvertPILImage','Normalize'] and ops[0]['size']==[1024,1024]
        assert not cfg.yaml_cfg['DINOv3STAs']['weights_path'] and not cfg.yaml_cfg['HGNetv2']['pretrained']
        prep=Compose(ops)
        ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
        assert ck['last_epoch']==99
        model=cfg.model
        ema=ck['ema']['module'];model.load_state_dict(ema,strict=True)
        verify_qkv_masks(model.state_dict(),ema)
        assert fingerprint(model)==DEIM_STATE
        del ema,ck
        def data():
            for k,y in sorted(frames.items()):
                with Image.open(RGB/y['file_name']) as im:
                    assert im.size==(y['width'],y['height'])==tuple(meta['dimensions'][Path(y['file_name']).stem])
                    x=tensor(prep,im.convert('RGB'),torch)
                yield x,[{'image_id':k,'orig_size':(y['width'],y['height'])}]
        return model.requires_grad_(False).float().eval().to(dev),cfg.postprocessor.eval().to(dev),ext.FinalQuery(model.decoder.dec_score_head[model.decoder.decoder.eval_idx]),data()
    if kind=='E':
        sys.path[:0]=[str(E_SRC),str(IRX_TOOLS),str(ROOT)]
        check((IRX_TOOLS/'irx_data.py','fde20f5455365c4a7f9828de0396d2b6b7a58f4075f29713ad83606ca4783b8e'))
        from engine.core import YAMLConfig
        from irx_data import configure,ir_stem
        cfg=configure(YAMLConfig(str(config),device=dev,resume=None,tuning=None))
        a=cfg.yaml_cfg['val_dataloader']; a['num_workers']=0
        ops=a['dataset'];ops['ann_file']=str(ANN['H'][0])
        assert Path(ops['img_folder']).resolve()==RGB.resolve()
        assert Path(ops['ir_folder']).resolve()==RGB.with_name('infrared').resolve()
        assert [v['type'] for v in ops['transforms']['ops']]==['Resize','ConvertPILImage','Normalize','StackIR']
        assert tuple(ops['transforms']['ops'][0]['size'])==(1024,1024)
        model=cfg.model;ir_stem.install(model)
        ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
        assert ck['last_epoch']==49 and ck['ema']['updates']==35000
        model.load_state_dict(ck['ema']['module'],strict=True)
        del ck
        assert model.decoder.decoder.eval_idx==3
        return model.requires_grad_(False).float().eval().to(dev),cfg.postprocessor.eval().to(dev),ext.FinalQuery(model.decoder.dec_score_head[3]),cfg.val_dataloader
    # R12 original package-native official loader, not newer RF Full50/RF100.
    sys.path.append(str(ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages'))
    from importlib.metadata import version
    from rfdetr import RFDETR
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule
    from e05_competition_eval import CLASSES
    assert version('rfdetr')=='1.12.1'
    check((RF_RECEIPT,'b7678d2e28ef47ff5424a505c5d624e6fb0480acd46a3d90dd0c2759fa042a56'))
    rec=read(RF_RECEIPT)
    assert rec['checkpoint_sha256']==h and rec['candidate_sha256']==OLDS['H','R'][1]
    ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    assert ck['epoch']==99
    wrap=RFDETR.from_checkpoint(p,trust_checkpoint=True,device=dev)
    net=wrap.model.model
    ema=next(v['average_model_state_dict'] for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
    net.load_state_dict({k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')},strict=True)
    assert fingerprint(net)==RF_STATE and list(wrap.class_names)==list(CLASSES)
    # Ignore only documented runtime device location, not resize or model settings.
    ref=dict(rec['model_config']); now=wrap.model_config.model_dump(mode='json')
    # The checkpoint was SHA/state-verified. The old Windows and current Linux
    # pretrain_weights entries name this same local run/last.ckpt, not an input mode.
    for cfg_meta in (ref,now):
        assert str(cfg_meta['pretrain_weights']).replace(chr(92),'/').endswith('/'+R12.name+'/last.ckpt')
    diff={k:(ref.get(k),now.get(k)) for k in set(ref)|set(now)
          if ref.get(k)!=now.get(k) and k not in ('device','pretrain_weights')}
    assert not diff, ('RF model config differs',diff)
    del ema,ck
    tc=TrainConfig(**{**read(config)['train'],'dataset_dir':str(RF_DATA),'num_workers':0,'eval_batch_size':1})
    here=tc.model_dump(mode='json')
    diff={k:(rec['train_config'].get(k),here.get(k)) for k in set(here)|set(rec['train_config'])
          if here.get(k)!=rec['train_config'].get(k) and k not in ('dataset_dir','output_dir')}
    assert not diff, ('RF train-eval config differs',diff)
    ds=RFDETRDataModule(wrap.model_config,tc);ds.setup('validate')
    b=read(RF_DATA/'valid/_annotations.coco.json')['images']
    assert len(b)==len(frames)
    # Local identical IDs or explicit same image/dim mapping if COCO formats use different IDs.
    rr={Path(v['file_name']).stem:(k,v) for k,v in frames.items()}
    kmap={}
    for x in b:
        k,v=rr[Path(x['file_name']).stem]
        assert (x['width'],x['height'])==(v['width'],v['height'])
        kmap[x['id']]=k
    assert len(kmap)==len(set(kmap.values()))==600
    def data():
        for im,t in ds.val_dataloader():
            s=t[0]; yield im,[{'image_id':kmap[int(s['image_id'])],'orig_size':s['orig_size']}]
    return net.requires_grad_(False).eval().to(dev),wrap.model.postprocess.eval().to(dev),ext.FinalQuery(net.class_embed,True),data()

def gather(raw,post,feat,width,height,pp,rgb_source,split):
    import torch
    if rgb_source=='R': score,lab,query=pp._select_topk(raw['pred_logits'])
    else:
        score,flat=raw['pred_logits'].sigmoid().flatten(1).topk(300,dim=-1)
        lab,query=flat%12,flat//12
    assert score.shape==query.shape==lab.shape==(1,300)
    assert torch.equal(score[0],post['scores']) and torch.equal(lab[0],post['labels'])
    assert feat.ndim==2 and feat.shape[1]==256
    labels=lab[0].tolist(); scores=score[0].float().tolist(); xy=post['boxes'].float().tolist()
    rows=[]; ordinal=[]
    if rgb_source=='D':
        from r7_rtdetr import candidate_box
        for n,(label,score,(a,b,c,d)) in enumerate(zip(labels,scores,xy)):
            item=candidate_box(label,(a/width,b/height,c/width,d/height),score)
            if item is not None:
                rows.append([item.category,*item.xywh,item.confidence]);ordinal.append(n)
    elif rgb_source=='R':
        from r12_rf_export_recovery import convert_detections
        from types import SimpleNamespace
        import numpy as np
        native=convert_detections(SimpleNamespace(xyxy=xy,confidence=scores,class_id=labels),width,height)
        rows=[[b.category,*b.xywh,b.confidence] for b in native]
        for n,(label,(a,b,c,d)) in enumerate(zip(labels,xy)):
            if label==12: continue
            if max(0.,min(width,c))>max(0.,min(width,a)) and max(0.,min(height,d))>max(0.,min(height,b)): ordinal.append(n)
        assert len(rows)==len(ordinal)
    else:
        converter=import_path('v2_ec_adapter',EC_READER).native_to_rows
        rows=converter(post,width,height)
        for n,(label,(a,b,c,d)) in enumerate(zip(labels,xy)):
            if 0<=label<12 and max(0.,min(width,c))>max(0.,min(width,a)) and max(0.,min(height,d))>max(0.,min(height,b)): ordinal.append(n)
        assert len(rows)==len(ordinal)
    ids=query[0,ordinal]
    cls=lab[0,ordinal]
    assert len(rows)>0 and len(rows)==len(ordinal) and torch.unique(ids*12+cls).numel()==len(rows)
    hidden=feat[ids].float().cpu()
    assert torch.isfinite(hidden).all()
    # Align new A E with R25 FP32 normalized archive storage; H E uses old adapter precision.
    geom=torch.tensor(rows,dtype=torch.float32 if rgb_source=='E' and split=='A' else torch.float64).to(torch.float64)
    return dict(rows=geom,raw_ordinal=torch.tensor(ordinal),query_id=ids.cpu(),
                native_feature=hidden if rgb_source=='E' else hidden.half())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices='AH');ap.add_argument('kind',choices='DER');ap.add_argument('out',type=Path)
    ap.add_argument('--cpu',action='store_true')
    a=ap.parse_args(); kind,split,root=a.kind,a.split,a.out.resolve()
    t0=time.monotonic()
    assert root.is_dir() and (split,kind)==('H','R')
    sys.path[:0]=[str(ROOT),str(IRX_TOOLS)]
    import torch
    import numpy as np
    if a.cpu: assert os.environ['CUDA_VISIBLE_DEVICES']==''
    else:
        import fcntl
        fd=int(os.environ['V2_GPU_FD'])
        assert os.path.samestat(os.fstat(fd),os.stat(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'))
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    check((NRF,CAP_SHA)); check((EC_READER,'3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7'))
    ext=import_path('pinned_nrf',NRF)
    dev='cpu' if a.cpu else 'cuda'
    frames=anno(split); bounds={Path(y['file_name']).stem:[y['width'],y['height']] for y in frames.values()}
    # Owner authorized D current numerical endpoint, without cross-joining old rows.
    # Only unchanged RF remains an exact archived identity gate; D/E histories
    # are separately identified and cannot contribute feature associations.
    old = None
    if not a.cpu:
        archive = check(OLDS[split,kind])
        if kind == 'R':
            old = read(archive)
    if old is not None:
        assert set(old)==set(bounds)
    model,pp,cap,loader=choose_loader(split,kind,frames,dev,root,ext)
    deadline=float(os.environ.get('V2_GPU_DEADLINE','1e30'))
    later=float(os.environ.get('V2_LATER_RESERVE','0'))
    bank={}; wall0=None; peak=0; hist=dict(images=0,ordered_exact_images=0,unordered_exact_rows=0,old_rows=0,current_rows=0)
    with torch.inference_mode():
        cap.attach()
        for j,(im,t) in enumerate(loader,1):
            y=frames[int(t[0]['image_id'])];stem=Path(y['file_name']).stem
            wid,hei=bounds[stem]; assert stem not in bank
            size=tuple(map(int,t[0]['orig_size']))
            assert size==((hei,wid) if kind=='R' else (wid,hei))
            if kind=='E':
                assert tuple(im.shape)==(1,6 if split=='H' else 3,1024,1024)
                assert im.dtype==torch.float32
            with torch.autocast(dev,dtype=torch.float16,enabled=kind=='R' and not a.cpu):
                raw=model(im.to(dev))
                feat=cap.get(raw)
                out=pp(raw,torch.tensor([size],device=dev))[0]
            if kind!='R':
                assert raw['pred_logits'].dtype==raw['pred_boxes'].dtype==feat.dtype==torch.float32
            z=gather(raw,out,feat,wid,hei,pp,kind,split)
            if old is not None:
                ref=np.asarray(old[stem],dtype=np.float64)
                now=z['rows'].numpy()
                # Diagnostic only: compare independently verified old geometry without
                # ever attaching its rows or IDs to this exact same-forward query bank.
                ordered=ref.shape==now.shape and np.array_equal(ref,now)
                overlap=len(ref) if ordered else sum((Counter(map(tuple,ref)) & Counter(map(tuple,now))).values())
                hist['images']+=1;hist['ordered_exact_images']+=int(ordered)
                hist['unordered_exact_rows']+=overlap;hist['old_rows']+=len(ref);hist['current_rows']+=len(now)
                if j==1:
                    atomic_json(root/'R-first-frame-history.json',dict(old_rows=len(ref),current_rows=len(now),
                          ordered_exact=bool(ordered),unordered_exact_rows=overlap,old_has_no_query_join=True))
            bank[stem]=z
            if a.cpu: break
            now=time.monotonic();peak=max(peak,torch.cuda.max_memory_reserved())
            assert peak<=4<<30 and now+2<deadline
            if j==8:wall0=now
            if j==32:
                estimated=(now-wall0)*(len(frames)-32)/24*1.20+8
                ok=now+estimated+later<deadline
                atomic_json(root/f'{kind}-first32.json',dict(images=32,funded=True,passed=ok,
                     source=kind,seconds=now-t0,projected_remaining_source_s=estimated,
                     downstream_reserve_s=later,remaining_GPU_s=deadline-now,peak_cuda_reserved=peak))
                assert ok,'projected shared GPU time would exceed hard cap'
            if j%100==0:print('V2 CAPTURE',split,kind,j,flush=True)
    if a.cpu:
        assert len(bank)==1 and not torch.cuda.is_initialized()
        print(json.dumps(dict(split=split,family=kind,success=True,cpu_real_frames=1,rows=len(next(iter(bank.values()))['rows']),
            channels=6 if split=='H' and kind=='E' else 3,old_geometry_gpu_exact='not tested on CPU',wall_s=time.monotonic()-t0)),flush=True)
        return
    assert set(bank)==set(bounds)
    p=root/f'{kind}.pt';temp=root/f'{kind}.pt.part'
    with temp.open('xb') as f:
        torch.save(bank,f);f.flush();os.fsync(f.fileno())
    temp.rename(p)
    # Exact same geometry consulted by downstream REF*. E's JSON uses plain stem mapping.
    cp=root/f'{kind}-rows.json.gz';temp=cp.with_name(cp.name+'.part')
    with gzip.open(temp,'xt',compresslevel=1,encoding='utf-8') as f:
        json.dump({s:z['rows'].tolist() for s,z in bank.items()},f,separators=(',',':'),allow_nan=False)
    temp.rename(cp)
    counts=sum(len(z['rows']) for z in bank.values())
    rf=kind=='R'
    mode=('fp16-native' if rf else 'fp32-native')
    rowprecision='float32 archived then exact-float64 extension' if split=='A' and kind=='E' else 'float64 native converter'
    rec=dict(split=split,kind=kind,images=len(bank),rows=counts,slot=SOURCE_SLOTS[kind] if split=='H' else kind+'_A',
             checkpoint_sha256=W[split,kind][1],config_sha256=CFG[split,kind][1],
             geometry_file=cp.name,geometry_sha256=sha(cp),filename=p.name,sha256=sha(p),
             modality='RGB+IR-real' if split=='H' and kind=='E' else 'RGB',
             precision=mode,view='native-whole-no-flip',candidate_dtype='float64',native_row_precision=rowprecision,
             hidden_dtype='float32' if kind=='E' else 'float16',raw_ordinal='real pre-NMS native post row',
             archive_sha256=OLDS[split,kind][1],archive_exact_all_images=None,
             independent_historical_geometry_comparison=hist,
             distinct_fp32_from_BF16=kind=='E',
             same_forward_query_row=True,
             historical_archive_role='separate_anchor_no_feature_join',
             endpoint_contract='R_current_FP16_same_weight',
             peak_cuda_reserved=peak,seconds=time.monotonic()-t0)
    atomic_json(root/f'{kind}-source.json',rec)
    print(json.dumps(rec),flush=True)
if __name__=='__main__': main()
