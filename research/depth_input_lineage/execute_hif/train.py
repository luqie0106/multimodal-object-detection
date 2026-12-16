"""Frozen paired short training: C native T stopgrad; G restores only that path."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import depth as hd
from collections import Counter

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
FA=ROOT/'runs/research/c3r-20261214a'
UP=ROOT/'runs/research/ecdet_x_migration_20261209/source-guarded-04/ecdetseg'
CFG=FA/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
CK=FA/'fa/final.pth'
A=FA/'A.json'
W='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
SOURCES={
    A:'69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665',
    FA/'A-manifest.txt':'98422525e17fdd0594de57fd44feb60a7c3b7154d25d19e45a5ad3587763f09e',
    FA/'split.json':'d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3',
    CFG:'463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
    FA/'src/quality.py':'e0fe08342f8d003f829467f6de753d593bf4025f4209834af81711a621822f68',
    UP/'engine/edgecrafter/decoder.py':'78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef',
    UP/'engine/edgecrafter/criterion.py':'561e20b547f88937a875cd4553e517b20fbd558a826b7c0bf0edaa42af0d3e26',
    UP/'engine/solver/ec_engine.py':'0ddbdd5032433e79867c3eddcc945177a56ad79f8d4b351bf3be21b9908b60c4',
    UP/'engine/data/transforms/container.py':'9a083cf5fb54946787b4c7848dfc379e632e4c675d828a09bbc0523e83b359d9',
}
CAP=5<<30
EPOCH=48
SEED=46
AGE=time.monotonic
sys.path[:0]=[str(FA/'src'),str(ROOT)]


def sha(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):d.update(data)
    return d.hexdigest()


def read(p): return json.loads(p.read_text())


def write(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)


def rng(loader):
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),
                python=random.getstate(),numpy=np.random.get_state(),
                sampler_generator=None if loader.generator is None else loader.generator.get_state())


def esc_save(dest,payload):
    tmp=dest.with_suffix('.tmp')
    torch.save(payload,tmp)
    tmp.replace(dest)


def run(arm):
    t0=AGE(); deadline=float(os.environ['NG_STAGE_DEADLINE'])
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert '5050' in torch.cuda.get_device_name(0) and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(CAP/torch.cuda.get_device_properties(0).total_memory)
    proof=read(JOB/'inputs.json')
    st=CK.stat()
    assert proof['weights_sha256']==W and [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==proof['weights_stat']
    assert all(sha(f)==v for f,v in SOURCES.items())
    import quality as q
    from engine.edgecrafter import decoder as ops
    assert Path(ops.__file__).resolve()==(UP/'engine/edgecrafter/decoder.py').resolve()
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    cfg=q.cfg()
    for item in ('val_dataloader','evaluator'): cfg.yaml_cfg.pop(item,None)
    assert Path(cfg.yaml_cfg['train_dataloader']['dataset']['ann_file'])==A
    net=cfg.model
    ch=torch.load(CK,map_location='cpu',weights_only=False)
    assert ch['last_epoch']==49 and ch['ema']['updates']==17500
    net.load_state_dict(ch['ema']['module'],strict=True); del ch
    net=net.cuda().requires_grad_(False).train()
    assert net.encoder.__class__.__name__=='HybridEncoder'
    bn=[m for m in net.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    for m in bn:m.eval()
    assert net.decoder.training and net.decoder.num_denoising>0
    frozen={n:v._version for n,v in net.state_dict(keep_vars=True).items() if not v.requires_grad}
    bn_check=[(b,b.detach().clone()) for m in bn for b in m.buffers(recurse=False) if b is not None]
    native=cfg.train_dataloader
    assert native.batch_size==2 and native.num_workers==2 and native.drop_last and len(native)==350
    assert len(native.dataset)==700 and set(native.dataset.ids)=={i['id'] for i in read(A)['images']}
    assert isinstance(native.sampler,torch.utils.data.RandomSampler)
    aug=native.dataset._transforms
    stopped={'Mosaic','RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop'}
    assert aug.policy=='stop_epoch' and set(aug.strong_augmentation)==stopped
    assert max(aug.stop_epoch,aug.mosaic_epoch)<=EPOCH and native.collate_fn.mixup_prob==0
    assert not native.persistent_workers
    criterion=cfg.criterion.cuda().train()
    hd.track(native.dataset)
    native.collate_fn=hd.Collate(native.collate_fn,native.dataset,True)
    adapter=hd.Adapter().cuda()
    trainable=dict(adapter.named_parameters())
    optim=torch.optim.AdamW(adapter.parameters(),lr=2e-4,betas=(.9,.999),weight_decay=.000125)
    ema={n:p.detach().clone() for n,p in trainable.items()}
    init={n:p.detach().clone() for n,p in trainable.items()}
    # First four batches of the fixed A order, with the same actual transforms.
    # No update or RNG drift: reset the seed and expel that loader iterator.
    hd.synthetic()
    net.eval()
    native.set_epoch(EPOCH)
    it=iter(native)
    prefix=[]
    with torch.inference_mode():
        for n in range(4):
            xx,tt,dep=next(it)
            xx=xx.cuda()
            zz,mm,stuff=hd.batch_planes(dep,'cuda',arm)
            for bf in (False,True):
                with torch.autocast('cuda',enabled=bf,dtype=torch.bfloat16):
                    f=net(xx)
                    g=hd.predict(net,adapter,xx,(zz,mm))
                for key in ('pred_logits','pred_boxes'):
                    assert torch.equal(f[key],g[key]),('initial detection parity',n,bf,key)
            prefix += [a[0] for a in stuff]
    del it,xx,tt,dep,zz,mm,f,g
    assert len(prefix)==8 and len(set(prefix))==8
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    net.train()
    for m in bn:m.eval()
    do=JOB/arm
    assert not any(do.iterdir()) if do.exists() else True
    do.mkdir(exist_ok=True)
    desc=dict(arm=arm,from_checkpoint=W,seed=SEED,guarded_source={str(k):v for k,v in SOURCES.items()},epochs=[48,49],
              trainable={k:list(v.shape) for k,v in trainable.items()},trainable_count=sum(p.numel() for p in trainable.values()),
              groups=['adapter'],lr=2e-4,betas=[.9,.999],wd=[.000125],clip=.1,prefix_ids=prefix,
              bn='fixed',ema=.99,horizontal_flip='native weak',disabled=sorted(stopped)+['mixup'],
              bf16_model=True,fp32_native_criterion=True,post_geometry_unchanged=True,batch=2,workers=2,fields=['dn','pre','FGL','DDF','LQE'])
    write(do/'settings.json',desc)
    count=0; first_end=None; peak=0; all_ids=[]; sample_digest=hashlib.sha256(); mask_digest=hashlib.sha256(); formats=Counter(); alive=set(); seen_content=0
    for e in (EPOCH,EPOCH+1):
        native.set_epoch(e)
        assert native.epoch==native.dataset.epoch==native.collate_fn.epoch==e
        seen=[]
        for i,(sample,targets,payload) in enumerate(native):
            if AGE()+1.5>=deadline:raise TimeoutError('stage GPU wall cap')
            seen.extend(int(t['image_id'].item()) for t in targets)
            assert len(targets)==2 and sample.shape==(2,3,1024,1024)
            sample_digest.update(sample[:, :, ::32, ::32].contiguous().numpy().tobytes())
            for t in targets:
                sample_digest.update(t['boxes'].contiguous().numpy().tobytes())
                sample_digest.update(t['labels'].contiguous().numpy().tobytes())
            sample=sample.cuda(); targets=[{k:v.cuda() for k,v in t.items()} for t in targets]
            dz,dm,mdata=hd.batch_planes(payload,'cuda',arm)
            for rec in mdata:
                mask_digest.update(json.dumps(rec[:5],separators=(',',':')).encode())
                formats[rec[2]]+=1
                seen_content+=rec[5]>0
            meta=dict(epoch=e,step=i,global_step=e*350+i,epoch_step=350)
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=hd.predict(net,adapter,sample,(dz,dm),targets)
            assert out['pred_logits'].dtype==torch.bfloat16 and {'dn_outputs','aux_outputs','enc_aux_outputs','pre_outputs','dn_meta','dn_pre_outputs'}<=set(out)
            with torch.autocast('cuda',enabled=False):
                terms=criterion(out,targets,**meta)
                loss=sum(terms.values())
            if not (terms and all(v.dtype==torch.float32 for v in terms.values()) and bool(torch.isfinite(loss))):
                raise FloatingPointError('nonfinite native criterion or precision drift')
            loss.backward()
            g=torch.nn.utils.clip_grad_norm_(tuple(trainable.values()),.1,error_if_nonfinite=True)
            p_live=bool(trainable['project.weight'].grad.abs().max()>0)
            optim.step()
            with torch.no_grad():
                if p_live:
                    assert not torch.equal(trainable['project.weight'],init['project.weight'])
                    if count<20: alive.add('project.weight')
                if count<20:
                    for k,v in trainable.items():
                        if not torch.equal(v,init[k]) and bool(v.grad.abs().max()>0): alive.add(k)
                for k,v in trainable.items(): ema[k].mul_(.99).add_(v,alpha=.01)
            count+=1
            peak=torch.cuda.max_memory_reserved()
            assert peak<=CAP
            if count==1: first_end=AGE()
            if count==20:
                assert ('project.weight' in alive and seen_content>0 and
                        ((arm=='T' and set(trainable)==alive) or (arm=='M' and len(alive)>1))),('depth update admission',arm,alive,seen_content)
                estimate=(AGE()-first_end)/19*1.2*(700-count+(700 if arm=='T' else 0))+25*(2 if arm=='T' else 1)
                write(do/'admission.json',dict(successful_updates=count,trainable_count=desc['trainable_count'],
                      projected_remaining_seconds=estimate,remaining_seconds=deadline-AGE(),reserved=peak,passed=estimate<deadline-AGE(),
                      updated=sorted(alive),content_nonempty=seen_content,formats=formats,elapsed_s=AGE()-t0))
                if estimate>=deadline-AGE(): raise TimeoutError('projected 700 updates over admitted training budget')
            if count<=20 or count%25==0:
                data=dict(arm=arm,updates=count,ema_updates=count,epoch=e,loss=float(loss.detach()),grad=float(g),
                          lr=2e-4,seconds=AGE()-t0,reserved_bytes=peak)
                with (do/'updates.jsonl').open('a') as f:f.write(json.dumps(data,allow_nan=False)+'\n')
                print('UPDATE',arm,count,data['loss'],data['seconds'],peak,flush=True)
            del out,terms,loss,dz,dm
        assert len(seen)==len(set(seen))==700 and set(seen)==set(native.dataset.ids)
        all_ids.append(seen)
        assert all(frozen[k]==v._version for k,v in net.state_dict(keep_vars=True).items() if k in frozen)
        assert all(torch.equal(b,v) for b,v in bn_check)
        outname=do/('final.pth' if e==49 else 'epoch48.pth')
        opts=optim.state_dict()
        assert all(int(q['step'])==count for q in opts['state'].values()),'effective optimizer clock mismatch'
        esc_save(outname,dict(parent=W,last_epoch=e,updates=count,adapter=adapter.state_dict(),ema=dict(module=ema,updates=count,decay=.99),
                              optimizer=opts,rng_state=rng(native),order=all_ids))
        if e==49:
            write(do/'train.json',dict(arm=arm,epochs=2,updates=count,ema_updates=count,final_checkpoint_sha=sha(outname),
                                         final_checkpoint_stat=outname.stat().st_size,order=all_ids,sample_payload_sha256=sample_digest.hexdigest(),seconds=AGE()-t0,
                                         frozen_versions_unchanged=True,bn_unchanged=True,depth_mask_sha256=mask_digest.hexdigest(),
                                         formats=formats,peak_reserved_bytes=peak,
                                         final_fp32_and_finite=all(v.dtype==torch.float32 and bool(torch.isfinite(v).all()) for v in ema.values())))
    assert count==700 and read(do/'train.json')['final_fp32_and_finite']
    print('TRAIN_COMPLETE',arm,count,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('T','M')
    run(sys.argv[1])
