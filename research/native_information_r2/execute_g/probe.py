"""A700 zero-update veto. Measure the real native criterion's local gradient at M."""
import itertools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import numpy as np
import torch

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
CAP=int(6.5*(1<<30))
EPOCH=48
SEED=46
N=20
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


def norm(t):
    return float(torch.linalg.vector_norm(t))


def compact(a,b,levels,ids,V):
    # In native BF16 the tensor cotangents have already been rounded; the signed
    # component arithmetic and the all-M Frobenius norms themselves are FP32.
    gd=a.float()
    gg=b.float()
    go=gg-gd
    if not all(bool(torch.isfinite(x).all()) for x in (gd,go,gg)):
        raise FloatingPointError('nonfinite gradient in the native split')
    nd,no,nt=(norm(x) for x in (gd,go,gg))
    if not all(math.isfinite(x) for x in (nd,no,nt)): raise FloatingPointError("non-finite norm")
    if no==0: raise RuntimeError('old path zero; not an informative ratio')
    def cosine(u,v,du,dv):
        return None if not (du and dv) else float(torch.dot(u.flatten(),v.flatten())/(du*dv))
    each=[]
    at=0
    for level,(h,w) in enumerate(levels):
        nxt=at+h*w
        x,y,z=(norm(g[:,at:nxt]) for g in (gd,go,gg))
        ab=(ids>=at)&(ids<nxt)
        chosen=int(ab.sum())
        valid=int(V[:,at:nxt].sum())
        each.append(dict(level=level,spatial=[h,w],selected=chosen,valid=valid,nd=x,no=y,nt=z,
                         squared_share_direct=x*x/(nd*nd) if nd else 0.,squared_share_old=y*y/(no*no),
                         squared_share_total=z*z/(nt*nt) if nt else 0.,
                         cosine=cosine(gd[:,at:nxt],go[:,at:nxt],x,y)))
        at=nxt
    assert at==len(gg[0])
    return dict(nd=nd,no=no,nt=nt,ratio=nd/no,cosine=cosine(gd,go,nd,no),levels=each,
                valid_m_rows=int(V.sum()),all_m_rows=gg.shape[0]*gg.shape[1])


class Seam:
    def __init__(self,net):
        self.dec=net.decoder
        assert self.dec.query_select_method=='default' and not self.dec.learn_query_content
        self.live=False
        self.state={}
        flatten=self.dec._get_encoder_input
        generate=self.dec._generate_anchors
        select=self.dec._select_topk
        generate_in=self.dec._get_decoder_input
        self.cert=False
        def get_memory(feats):
            M,shapes=flatten(feats)
            if self.live:
                # All model parameters remain frozen. The local coordinate M can be a leaf.
                M=M.detach().requires_grad_(True)
                self.state.update(M=M,levels=shapes)
            return M,shapes
        def get_valid(*args,**kwargs):
            ret=generate(*args,**kwargs)
            if self.live:self.state['valid']=ret[1]
            return ret
        def get_selected(M,p,anc,n):
            ret=select(M,p,anc,n)
            if self.live:
                ids=p.max(-1).values.topk(n,dim=-1).indices
                # Identity assertion is needed once: compare native gather to recovered discrete IDs.
                if self.cert:
                    assert torch.equal(M.gather(1,ids[...,None].expand(-1,-1,M.shape[-1])),ret[0])
                self.state.update(ids=ids,gather=ret[0])
            return ret
        def get_content(M,shapes,denoising_logits=None,denoising_bbox_unact=None):
            content,ref,enc_boxes,enc_logits=generate_in(M,shapes,denoising_logits,denoising_bbox_unact)
            if self.live:
                # The shared gather also feeds the original encoder-bbox head.
                # Make a distinct same-value view consumed by ordinary queries **only**.
                # Taking grad at the shared gather itself would count encoder supervision as G.
                T_view=self.state['gather'].view_as(self.state['gather'])
                assert T_view.requires_grad and T_view.shape[1]==300 and M is self.state['M']
                direct=T_view if denoising_logits is None else torch.concat((denoising_logits,T_view),dim=1)
                if self.cert:
                    assert torch.equal(direct,content) and ref.requires_grad is False
                    assert direct.shape==content.shape and direct.dtype==content.dtype
                self.state['T_view']=T_view
                return direct,ref,enc_boxes,enc_logits
            return content,ref,enc_boxes,enc_logits
        self.dec._get_encoder_input=get_memory
        self.dec._generate_anchors=get_valid
        self.dec._select_topk=get_selected
        self.dec._get_decoder_input=get_content


def run():
    t0=AGE()
    hard=float(os.environ['NATIVEG_GPU_DEADLINE'])
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert '5050' in torch.cuda.get_device_name(0) and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(CAP/torch.cuda.get_device_properties(0).total_memory)
    actual={str(f):sha(f) for f in SOURCES}
    assert actual=={str(f):v for f,v in SOURCES.items()}
    rec=read(FA/'fa/run_receipt.json')
    assert rec['status']=='passed' and rec['attempts'][-1]['final_checkpoint_sha256']==W
    assert rec['attempts'][-1]['data_contract']['train']['sha256']==SOURCES[A]
    assert sha(CK)==W
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    import quality as q
    from engine.edgecrafter import decoder as ops
    assert Path(ops.__file__).resolve()==(UP/'engine/edgecrafter/decoder.py').resolve()
    cfg=q.cfg()
    cfg.yaml_cfg.pop('val_dataloader',None)
    cfg.yaml_cfg.pop('evaluator',None)
    assert Path(cfg.yaml_cfg['train_dataloader']['dataset']['ann_file'])==A
    m=cfg.model
    ch=torch.load(CK,map_location='cpu',weights_only=False)
    assert ch['last_epoch']==49 and ch['ema']['updates']==17500
    m.load_state_dict(ch['ema']['module'],strict=True)
    del ch
    net=m.cuda().requires_grad_(False).train()
    bn=[z for z in net.modules() if isinstance(z,torch.nn.modules.batchnorm._BatchNorm)]
    for module in bn: module.eval()
    bn_state=[(p,p.detach().clone()) for z in bn for p in z.buffers(recurse=False) if p is not None]
    versions={name:(id(t),t._version) for name,t in net.state_dict(keep_vars=True).items()}
    assert all(not z.training for z in bn) and net.decoder.training and net.decoder.num_denoising>0
    criterion=cfg.criterion.cuda().train()
    seam=Seam(net)
    native=cfg.train_dataloader
    assert native.batch_size==2 and native.num_workers==2 and native.drop_last
    native.set_epoch(EPOCH)
    aug=native.dataset._transforms
    stopped={'Mosaic','RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop'}
    assert aug.policy=='stop_epoch' and set(aug.strong_augmentation)==stopped
    assert native.epoch==native.dataset.epoch==EPOCH and aug.stop_epoch<=EPOCH and aug.mosaic_epoch<=EPOCH
    assert native.collate_fn.mixup_prob==0 and native.collate_fn.epoch==EPOCH
    a=read(A); manifest=(FA/'A-manifest.txt').read_text().splitlines()
    assert len(a['annotations'])==5093 and len(manifest)==len(a['images'])==700
    assert manifest==[f['file_name'] for f in a['images']]
    expected=[f['id'] for f in a['images'][:2*N]]
    ids={k:i for i,k in enumerate(native.dataset.ids)}
    assert set(ids)=={f['id'] for f in a['images']}
    class VerifiedSubset(torch.utils.data.Dataset):
        def __len__(self): return len(expected)
        def __getitem__(self,i):
            sample=native.dataset[ids[expected[i]]]
            # CocoDetection propagates its epoch lazily at each actual image read.
            # Inspect inside the worker *after* its original __getitem__.
            assert native.dataset.epoch==aug.cur_epoch==EPOCH
            assert aug.policy=='stop_epoch' and aug.cur_epoch>=max(aug.stop_epoch,aug.mosaic_epoch)
            return sample
    subset=VerifiedSubset()
    fixed=torch.utils.data.DataLoader(subset,batch_size=2,drop_last=True,shuffle=False,num_workers=2,
                                     collate_fn=native.collate_fn,generator=torch.Generator().manual_seed(SEED))
    seen=[];batches=[]
    write(JOB/'inputs.json',dict(sources=actual,weights=W,batch_size=2,batches=N,workers=2,eval_epoch_marker=EPOCH,
          data_order='first 40 rows of authoritative A.json/A-manifest', expected_ids=expected,
          disabled_ops=sorted(stopped)+['mixup'],verified_lazy_transform_epoch_after_each_getitem=True,kept_weak_flip=True,native_fp32_criterion=True,native_dn=True,
          read_split='A700 only',updates=0,old_decoder_requires_grad=False,
          denominator='whole flattened post-projector memory M including invalid/unselected rows'))
    for i,(sample,targets) in enumerate(fixed):
        seen.extend(int(t['image_id'].item()) for t in targets)
        assert seen==expected[:len(seen)] and len(targets)==2 and tuple(sample.shape)==(2,3,1024,1024)
        sample=sample.cuda()
        targets=[{k:v.cuda() for k,v in t.items()} for t in targets]
        meta=dict(epoch=EPOCH,step=i,global_step=EPOCH*len(native)+i,epoch_step=len(native))
        if i==0:
            seam.live=False
            # This in-memory fork only restores the prefix of the same probe
            # needed for the native-equivalence check. No RNG object is serialized.
            with torch.random.fork_rng(devices=[0]),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                C=net(sample,targets=targets)
        seam.live=True
        seam.cert=i==0
        seam.state.clear()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net(sample,targets=targets)
        assert {'dn_outputs','aux_outputs','enc_aux_outputs','pre_outputs','dn_meta','dn_pre_outputs'}<=set(out) and out['pred_logits'].dtype==torch.bfloat16
        if i==0:
            assert exact(out,C), 'C and G native forward differ at identical RNG'
            del C
        with torch.autocast('cuda',enabled=False):
            terms=criterion(out,targets,**meta)
            assert terms and all(v.dtype==torch.float32 and bool(torch.isfinite(v).all()) for v in terms.values())
            loss=sum(terms.values())
        M=seam.state['M']; T=seam.state['T_view']; I=seam.state['ids']
        V=seam.state['valid'].to(torch.bool).expand(M.shape[0],-1,-1)
        assert V.shape==M.shape[:2]+(1,) and I.shape==(2,300)
        gtot,dT=torch.autograd.grad(loss,(M,T),retain_graph=False,allow_unused=False)
        with torch.no_grad():
            d=torch.zeros_like(M,dtype=torch.float32)
            d.scatter_add_(1,I[...,None].expand(-1,-1,M.shape[-1]),dT.float())
            d.mul_(V)
            row=compact(d,gtot,seam.state['levels'],I,V)
            row.update(batch=i,native_first_batch_equal=True if i==0 else None,loss=float(loss.detach()),
                       g_memory_dtype=str(gtot.dtype),g_T_dtype=str(dT.dtype),
                       reserved_bytes=torch.cuda.max_memory_reserved(),seconds=AGE()-t0)
            assert row['reserved_bytes']<=CAP
            batches.append(row)
            with (JOB/'batch-statistics.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print('BATCH',i+1,'ratio',row['ratio'],'cos',row['cosine'],'vram',row['reserved_bytes'],flush=True)
        del out,terms,loss,gtot,dT,T,M,d,V
        seam.state.clear()
        if i==3:
            rem=AGE()-t0
            need=rem+(N-i-1)*(batches[-1]['seconds']-batches[0]['seconds'])/i*1.2+4
            assert t0+need<=hard-1,'projected execution beyond GPU hard limit'
        assert AGE()<hard-1,'GPU wall budget'
    assert seen==expected and len(batches)==N
    ratios=[b['ratio'] for b in batches]
    median=statistics.median(ratios)
    assert versions=={name:(id(t),t._version) for name,t in net.state_dict(keep_vars=True).items()}
    assert all(torch.equal(p,b) for p,b in bn_state)
    assert all(x.grad is None and not x.requires_grad for x in net.parameters())
    stop=median<.05
    write(JOB/'report.json',dict(decision='STOP' if stop else 'PAIRED_SHORT_TRAINING_REVIEW_ONLY',
           batches=N,images=len(seen),grad_finite=True,median_ratio=median,threshold=.05,
           min_ratio=min(ratios),max_ratio=max(ratios),negative_cosine_batches=sum(
               b['cosine'] is not None and b['cosine']<0 for b in batches),
           median_cosine=statistics.median(b['cosine'] for b in batches if b['cosine'] is not None)
                     if any(b['cosine'] is not None for b in batches) else None,
           optimizer_steps=0,ema_updates=0,weights_bn_and_buffers_unchanged=True,
           frozen_C_G_forward_same_rng=True,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
           seconds=AGE()-t0,per_batch=batches))
    print('TERMINAL',median,'STOP' if stop else 'PAIRED_SHORT_TRAINING_REVIEW_ONLY',flush=True)


if __name__=='__main__':
    run()
