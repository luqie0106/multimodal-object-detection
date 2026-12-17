"""Single low-priority CPU preflight: strict full EMA, actual decoder + eval parity."""
import os
from pathlib import Path
import time
import resource
import random
import torch
from test_util import tree_equal
from train import CK,DENSE,JOB,ROOT,SOURCES,W,read,sha,write
from dense_head import create,assignment
from seam import IsolatedQueries

def main():
    begin=time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(sha(p)==v for p,v in SOURCES.items())
    st=CK.stat()
    weights_stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
    rr=read(DENSE/'train/run_receipt.json')
    last=rr['attempts'][-1]
    assert rr['status']=='passed' and last['status']=='passed'
    assert last['final_checkpoint_sha256']==W and last['ema_step_guard']=={'ema_updates':17500,'optimizer_steps':17500,'ema_calls_without_step':0}
    assert sha(CK)==W
    import quality as q
    cfg=q.cfg()
    cfg.yaml_cfg.update(device='cpu')
    md=cfg.model
    md.add_module('dense_aux',create(torch))
    with torch.no_grad():
        state=torch.load(CK,map_location='cpu',weights_only=False,mmap=True)
        assert state['ema']['updates']==17500 and state['last_epoch']==49
        assert sum(k.startswith('dense_aux.') for k in state['ema']['module'])==8
        md.load_state_dict(state['ema']['module'],strict=True)
        del state
    d=md.decoder.train()
    assert d.num_queries==300 and d.num_denoising>0 and d.decoder.segmentation_head is None
    assert tuple(d.feat_strides)==(8,16,32)
    torch.manual_seed(92)
    random.seed(13)
    feats=[torch.randn(2,256,n,n,requires_grad=True) for n in (16,8,4)]
    targets=[dict(labels=torch.tensor([2,4]),boxes=torch.tensor([[.29,.28,.12,.15],[.64,.62,.13,.10]])),
             dict(labels=torch.tensor([1]),boxes=torch.tensor([[.17,.18,.10,.15]]))]
    def native():
        saved=[]
        hook=d.decoder.register_forward_pre_hook(lambda m,a,kw:saved.append(kw['attn_mask'].detach().clone()),with_kwargs=True)
        rng=torch.get_rng_state()
        out=d(feats,targets=targets)
        next_rng=torch.get_rng_state()
        hook.remove()
        return out,saved,rng,next_rng
    base,mask,r0,r1=native()
    seam=IsolatedQueries(md)
    torch.set_rng_state(r0)
    result,other,_,r2=native()
    assert tree_equal(result,base) and torch.equal(r1,r2)
    assert len(mask)==len(other)==1 and torch.equal(mask[0],other[0])
    site=[(0,34,0),(0,70,1),(1,53,0)]
    preds=torch.tensor([[.21,.23,.42,.41],[.59,.55,.76,.73],[.08,.08,.26,.26]])
    prop=[(0,site,torch.tensor([.8,.6,.7]),preds)]
    traces=[]
    saved_hook=d.decoder.register_forward_pre_hook(lambda m,a,kw:traces.append((a[1].detach().clone(),a[2].detach().clone(),kw['attn_mask'])),with_kwargs=True)
    def deliberate_rng(m,a):
        torch.rand(1)
    stochastic=d.decoder.register_forward_pre_hook(deliberate_rng)
    rr=torch.get_rng_state()
    out,used=seam(prop,targets)
    assert torch.equal(rr,torch.get_rng_state()) and used==3 and torch.isfinite(out)
    gd,gv=torch.autograd.grad(out,(d.dec_score_head[3].weight,feats[0]),allow_unused=False)
    assert gd.norm()>0 and gv.norm()>0
    # With fixed predicted hypotheses and owner identities, even changing both GT
    # classes and GT coordinates cannot change any auxiliary decoder input.
    d(feats,targets=targets); traces.clear()
    mirrored=[dict(labels=(t['labels']+1)%12,boxes=t['boxes']+.05) for t in targets]
    changed,_=seam(prop,mirrored)
    assert len(traces)==1
    rhs=traces[0]
    d(feats,targets=targets); traces.clear()
    again,_=seam(prop,targets)
    assert tree_equal(traces[0],rhs)
    assert rhs[0].shape[1]==2 and torch.equal(rhs[2],~torch.eye(2,dtype=torch.bool))
    assert not torch.equal(changed,again)
    stochastic.remove();saved_hook.remove()
    d.eval();d.eval_spatial_size=None
    with torch.inference_mode():
        wrapped=d(feats)
        assert seam.cache is None
        seam.close()
        orig=d(feats)
    assert tree_equal(wrapped,orig) and orig['pred_logits'].shape==(2,300,12)
    assert weights_stat==[CK.stat().st_dev,CK.stat().st_ino,CK.stat().st_size,CK.stat().st_mtime_ns]
    receipt=dict(pass_cpu=True,weights_sha256=W,weights_stat=weights_stat,post_dense_updates=17500,
        exact_native_dn_outputs_mask_rng=True,capture_free_ordinary_export=True,aux_supervision_independence=True,
        rng_isolation=True,aux_selected=used,aux_decoder_grad=float(gd.norm()),aux_input_grad=float(gv.norm()),
        seconds=time.monotonic()-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu_core_seconds=sum(getattr(resource.getrusage(resource.RUSAGE_SELF),k) for k in ('ru_utime','ru_stime')))
    write(JOB/'inputs.json',receipt)
    print(receipt,flush=True)

if __name__=='__main__':
    main()
