"""Paired 700 effective post-augmentation updates; decoder-only supervision delta."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from dense_head import create, auxiliary
from seam import IsolatedQueries

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
FA=ROOT/'runs/research/c3r-20261214a'
UP=ROOT/'runs/research/ecdet_x_migration_20261209/source-guarded-04/ecdetseg'
CFG=FA/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
DENSE=ROOT/'runs/research/ecdet-dense-a700-20261216a-mosaiclog'
CK=DENSE/'train/final.pth'
A=FA/'A.json'
W='8ce7df4bd77f54dba336fca17da764120748866c38cc81b97d9c3a2abd0a8bd3'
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
CAP=int(6.6*(1<<30))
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


def exact(x,y):
    if isinstance(x,torch.Tensor):
        return isinstance(y,torch.Tensor) and x.dtype==y.dtype and torch.equal(x,y)
    if isinstance(x,dict):
        return isinstance(y,dict) and x.keys()==y.keys() and all(exact(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):
        return type(x) is type(y) and len(x)==len(y) and all(exact(a,b) for a,b in zip(x,y))
    return type(x) is type(y) and x==y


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
    ch=torch.load(CK,map_location='cpu',weights_only=False,mmap=True)
    assert ch['last_epoch']==49 and ch['ema']['updates']==17500
    with torch.random.fork_rng(devices=[]):
        net.add_module('dense_aux',create(torch))
    net.load_state_dict(ch['ema']['module'],strict=True); del ch
    net=net.cuda().train()
    assert net.encoder.__class__.__name__=='HybridEncoder'
    for name,p in net.named_parameters():
        p.requires_grad_(p.requires_grad and name.startswith(('encoder.','decoder.','dense_aux.')))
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
    trainable={k:v for k,v in net.named_parameters() if v.requires_grad}
    normnames={f'{n}.{k}' if n else k for n,m in net.named_modules()
               if isinstance(m,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.LayerNorm,torch.nn.GroupNorm,
                                torch.nn.modules.instancenorm._InstanceNorm)) or 'norm' in type(m).__name__.lower()
               for k,_ in m.named_parameters(recurse=False)}
    decay=[k for k in trainable if not k.endswith('bias') and k not in normnames]
    nodecay=[k for k in trainable if k not in decay]
    assert decay and nodecay
    optim=torch.optim.AdamW([dict(params=[trainable[k] for k in decay],weight_decay=.000125),
                            dict(params=[trainable[k] for k in nodecay],weight_decay=0.)],
                           lr=1e-5,betas=(.9,.999))
    ema={n:p.detach().clone() for n,p in trainable.items()}
    seam=IsolatedQueries(net) if arm=='P' else None
    feat=[]
    net.encoder.register_forward_hook(lambda m,a,o:feat.extend(o))
    do=JOB/arm
    assert not any(do.iterdir()) if do.exists() else True
    do.mkdir(exist_ok=True)
    desc=dict(arm=arm,from_checkpoint=W,seed=SEED,guarded_source={str(k):v for k,v in SOURCES.items()},epochs=[48,49],
              trainable={k:list(v.shape) for k,v in trainable.items()},trainable_count=sum(p.numel() for p in trainable.values()),
              groups=dict(decay=decay,no_decay=nodecay),lr=1e-5,betas=[.9,.999],wd=[.000125,0.],clip=.1,
              bn='fixed',ema=.99,horizontal_flip='native weak',disabled=sorted(stopped)+['mixup'],
              bf16_model=True,fp32_native_criterion=True,post_geometry_unchanged=True,batch=2,workers=2,fields=['dn','pre','FGL','DDF','LQE'])
    write(do/'settings.json',desc)
    count=0; first_end=None; peak=0; all_ids=[]; sample_digest=hashlib.sha256(); query_total=0; proof_aux=None
    for e in (EPOCH,EPOCH+1):
        native.set_epoch(e)
        assert native.epoch==native.dataset.epoch==native.collate_fn.epoch==e
        seen=[]
        for i,(sample,targets) in enumerate(native):
            if AGE()+1.5>=deadline:raise TimeoutError('stage GPU wall cap')
            seen.extend(int(t['image_id'].item()) for t in targets)
            assert len(targets)==2 and sample.shape==(2,3,1024,1024)
            sample_digest.update(sample[:, :, ::32, ::32].contiguous().numpy().tobytes())
            for t in targets:
                sample_digest.update(t['boxes'].contiguous().numpy().tobytes())
                sample_digest.update(t['labels'].contiguous().numpy().tobytes())
            sample=sample.cuda(); targets=[{k:v.cuda() for k,v in t.items()} for t in targets]
            meta=dict(epoch=e,step=i,global_step=e*350+i,epoch_step=350)
            assert not feat
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(sample,targets=targets)
            assert out['pred_logits'].dtype==torch.bfloat16 and {'dn_outputs','aux_outputs','enc_aux_outputs','pre_outputs','dn_meta','dn_pre_outputs'}<=set(out)
            with torch.autocast('cuda',enabled=False):
                terms=criterion(out,targets,**meta)
                dl=auxiliary(torch,net.dense_aux,feat,targets,collect_owners=seam is not None)
                loss=sum(terms.values())+dl[0]
            feat.clear()
            if seam is not None:
                qloss,selected=seam(dl[2],targets)
                query_total+=selected
                assert selected<=2*16
                if proof_aux is None and selected:
                    bridge=[next(v for k,v in trainable.items() if k=='decoder.dec_score_head.3.weight'),
                            next(v for k,v in trainable.items() if k.startswith('encoder.') and '.conv.weight' in k)]
                    gaux=torch.autograd.grad(qloss,bridge,retain_graph=True,allow_unused=False)
                    proof_aux=[float(x.float().norm()) for x in gaux]
                    assert all(x>0 and x<float('inf') for x in proof_aux)
                loss=loss+qloss
                del qloss
            if not (terms and all(v.dtype==torch.float32 for v in terms.values()) and bool(torch.isfinite(loss))):
                raise FloatingPointError('nonfinite native criterion or precision drift')
            loss.backward()
            g=torch.nn.utils.clip_grad_norm_(tuple(trainable.values()),.1,error_if_nonfinite=True)
            first=count==0
            if first: assert float(g)>0
            optim.step()
            with torch.no_grad():
                if first:
                    changed=sum(not torch.equal(v,ema[k]) for k,v in trainable.items())
                    assert changed>0,'optimizer did not change a HybridEncoder parameter'
                    print('FIRST_UPDATE',arm,changed,float(g),flush=True)
                for k,v in trainable.items(): ema[k].mul_(.99).add_(v,alpha=.01)
            count+=1
            peak=torch.cuda.max_memory_reserved()
            assert peak<=CAP
            if count==1: first_end=AGE()
            if count==20:
                estimate=(AGE()-first_end)/19*1.2*(700-count)
                if arm=='P': assert query_total>0 and proof_aux is not None
                write(do/'admission.json',dict(successful_updates=count,trainable_count=desc['trainable_count'],
                      projected_remaining_seconds=estimate,remaining_seconds=deadline-AGE(),reserved=peak,
                      added_query_count=query_total,decoder_encoder_norm=proof_aux,passed=estimate<deadline-AGE()))
                if estimate>=deadline-AGE(): raise TimeoutError('projected 700 updates over admitted training budget')
            if count<=20 or count%25==0:
                data=dict(arm=arm,updates=count,ema_updates=count,epoch=e,loss=float(loss.detach()),grad=float(g),
                          lr=1e-5,seconds=AGE()-t0,reserved_bytes=peak)
                with (do/'updates.jsonl').open('a') as f:f.write(json.dumps(data,allow_nan=False)+'\n')
                print('UPDATE',arm,count,data['loss'],data['seconds'],peak,flush=True)
            del out,terms,loss,dl
        assert len(seen)==len(set(seen))==700 and set(seen)==set(native.dataset.ids)
        all_ids.append(seen)
        raw=net.state_dict()
        assert all(frozen[k]==v._version for k,v in net.state_dict(keep_vars=True).items() if k in frozen)
        assert all(torch.equal(b,v) for b,v in bn_check)
        # Same epoch data order and per-batch native torch RNG sequence; C's
        # sealed receipt only consulted by the scorer after both endpoints.
        opts=optim.state_dict()
        assert opts['state'] and all(int(q['step'])==count for q in opts['state'].values()),'effective optimizer clock mismatch'
        if e==49:
            full_ema={k:(ema[k] if k in ema else v) for k,v in raw.items()}
            outname=do/'final.pth'
            esc_save(outname,dict(last_epoch=e,updates=count,ema=dict(module=full_ema,updates=count,decay=.99),
                                  order=all_ids,mother=W))
        if e==49:
            write(do/'train.json',dict(arm=arm,epochs=2,updates=count,ema_updates=count,final_checkpoint_sha=sha(outname),
                                         final_checkpoint_stat=outname.stat().st_size,order=all_ids,sample_payload_sha256=sample_digest.hexdigest(),seconds=AGE()-t0,
                                         added_queries=query_total,first_positive_decoder_encoder_gradient=proof_aux,frozen_versions_unchanged=True,bn_unchanged=True,peak_reserved_bytes=peak,
                                         final_fp32_and_finite=all(v.dtype==torch.float32 and bool(torch.isfinite(v).all()) for v in ema.values())))
    assert count==700 and read(do/'train.json')['final_fp32_and_finite']
    print('TRAIN_COMPLETE',arm,count,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('C','P')
    run(sys.argv[1])
