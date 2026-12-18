"""CPU only: original-size native backbone + reduced fixture for full autograd."""
import hashlib,json,math,os,time
from pathlib import Path
import torch
import torch.nn.functional as F
import fit
from feed import loader
import freeze

def frozen_hash(m):
    h=hashlib.sha256()
    for n,t in m.backbone.state_dict().items():
        h.update(n.encode());h.update(str(t.dtype).encode())
        q=t.detach().contiguous().reshape(-1).view(torch.uint8)
        h.update(memoryview(q.numpy()))
    return h.hexdigest()

@torch.no_grad()
def storage_counterfactual(m):
    # Round one tensor at a time, never mutate model weights or build a shadow.
    ss=err=maxabs=0.;counts=changed=0
    for t in m.backbone.parameters():
        assert t.dtype==torch.float32
        q=t.to(torch.bfloat16)
        y=t-q.float()
        ss+=float(t.norm().square());err+=float(y.norm().square())
        maxabs=max(maxabs,float(y.abs().max()))
        changed+=int(torch.count_nonzero(y))
        counts+=t.numel()
    return dict(fp32_param_bytes=4*counts,bf16_param_bytes_hypothetical=2*counts,
                relative_l2=math.sqrt(err/ss),max_abs=maxabs,changed_elements=changed,
                total_elements=counts,ever_cast_the_model=False)

def checkpoint_unit():
    # Dropout + CPU autocast: recompute must capture autocast dtype and restore
    # RNG. This is a parity fixture, not a model/prediction ablation.
    ref=torch.nn.Linear(8,6)
    drop_ids=[]
    def block(x):
        v=ref(x)
        drop_ids.append(str(v.dtype))
        return F.dropout(v,p=.27,training=True)
    x=torch.randn(4,8,requires_grad=True)
    def f(use):
        torch.manual_seed(998);ref.zero_grad(set_to_none=True);x.grad=None;drop_ids.clear()
        with torch.autocast('cpu',dtype=torch.bfloat16):
            y=(torch.utils.checkpoint.checkpoint(block,x,use_reentrant=False,preserve_rng_state=True)
                if use else block(x))
        after=torch.get_rng_state().clone()
        y.float().square().sum().backward()
        assert torch.equal(after,torch.get_rng_state())
        return y.detach(),ref.weight.grad.clone(),x.grad.clone(),list(drop_ids)
    a=f(False);b=f(True)
    assert all(torch.equal(x,y) for x,y in zip(a[:3],b[:3]))
    assert a[3]==['torch.bfloat16'] and b[3]==['torch.bfloat16','torch.bfloat16']
    return dict(direct=a[3],checkpoint=b[3],rng_unchanged_after_backward=True,output_and_grad_exact=True)

def reduce_only_for_cpu_fixture(pack):
    x=pack['inputs'];H,W=x.shape[-2:]
    s=384/1024
    h,w=round(H*s),round(W*s)
    v=pack['data_samples'][0]
    ih,iw=v.img_shape
    assert (ih,iw)==(H,W)
    v.gt_instances.bboxes.mul_(torch.tensor([w/W,h/H,w/W,h/H]))
    v.set_metainfo(dict(img_shape=(h,w),pad_shape=(h,w),batch_input_shape=(h,w)))
    return dict(inputs=F.interpolate(x,size=(h,w),mode='bilinear',align_corners=False),
                data_samples=pack['data_samples'])

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import cv2
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.manual_seed(fit.S)
    t0=time.monotonic()
    cp=checkpoint_unit()
    prior=json.loads((fit.HERE/'cpu-admission.json').read_text())
    rows=[x for x in fit.annotation() if x[0]['width']==1920 and x[0]['height']==1080][:2]
    ld=loader(rows)
    for j,(a,r) in enumerate(zip(ld,rows)):
        b=fit.raw_batch(r,bool(j%2))
        assert all(torch.equal(x,y) for x,y in zip(a[:3],b[:3])) and a[3]==b[3]
    del ld,a,b
    print('PASS native loader serial identity + two workers / checkpoint parity',flush=True)
    m,ident=freeze.build(prior['weights_sha256'])
    p=freeze.opt_groups(m)
    assert all(x.dtype==torch.float32 for x in m.backbone.parameters())
    before_sig=freeze.signature(m)
    h0=frozen_hash(m)
    stats=freeze.sizes(m)
    storage=storage_counterfactual(m)
    pack=fit.batch(m,rows[0],'cpu')
    shapes=list(pack['inputs'].shape)
    x0=pack['inputs'].detach().requires_grad_(True)
    n_saved=[0]
    def packed(q):n_saved[0]+=1;return q
    with torch.autograd.graph.saved_tensors_hooks(packed,lambda q:q):
        x=m.backbone(x0)
    native=[dict(shape=list(q.shape),dtype=str(q.dtype),bytes=q.numel()*q.element_size(),
                 requires_grad=q.requires_grad) for q in x]
    assert n_saved[0]==0 and x0.grad is None and all(q.grad_fn is None for q in x)
    m.eval();m.train()
    freeze.check_immutable(m,before_sig)
    print('PASS official native Swin freeze/no-saved-tensor',native,stats,flush=True)
    del x,x0
    pfix=fit.safe_loss(m,torch,'cpu')
    hung=freeze.install_precision_checks('cpu')
    f=reduce_only_for_cpu_fixture(pack)
    observed={}
    handles=[]
    def dtype_hook(name,limit=1):
        def hook(_m,_x,ys):
            observed.setdefault(name,[])
            if len(observed[name])>=limit:return
            observed[name].append([str(t.dtype) for t in freeze.tensor_leaves(ys)])
        return hook
    stem=next((layer for name,layer in m.backbone.named_modules() if isinstance(layer,torch.nn.Conv2d)))
    handles.append(stem.register_forward_hook(dtype_hook('swin_stem')))
    feeding=[]
    def feed_witness(_m,args):
        a=args[0]
        assert len(a)==len(native)==len(m.neck.convs)
        assert all(t.grad_fn is None and not t.requires_grad for t in a)
        feeding.extend(str(t.dtype) for t in a)
    handles.append(m.neck.register_forward_pre_hook(feed_witness))
    for name,l in (('neck',m.neck),('encoder',m.query_head.transformer.encoder),('decoder',m.query_head.transformer.decoder)):
        handles.append(l.register_forward_hook(dtype_hook(name)))
    cp_calls=[]
    def cp_hook(_m,_x):
        cp_calls.append((torch.is_autocast_enabled('cpu'),str(torch.get_autocast_dtype('cpu'))))
    handles.extend(l.register_forward_pre_hook(cp_hook) for l in m.query_head.transformer.encoder.layers)
    cp_region=[]
    for layer in m.query_head.transformer.encoder.layers:layer._mmd_cpu_region_trace=cp_region
    # Actual graph includes all model heads and all encoder layers. Use BF16 AMP
    # on CPU only here; reduced-resolution fixture is not a GPU admission.
    with torch.autocast('cpu',dtype=torch.bfloat16):
        loss,parts=fit.loss_parts(m,f,torch,'cpu',amp_cpu_fixture=True)
    loss.backward()
    assert len(cp_calls)==6 and all(x==(True,'torch.bfloat16') for x in cp_calls)
    assert len(cp_region)==12 and all(x==(True,'torch.bfloat16') for x in cp_region),cp_region
    assert observed['swin_stem']==[['torch.bfloat16']]
    grads=freeze.group_grad(m)
    norm=torch.nn.utils.clip_grad_norm_(p,.1,error_if_nonfinite=True)
    from ops_bridge import CALLS
    assert all(CALLS[k]>0 for k in ('msda','roi_align','nms')), CALLS
    # MMDet selects pure torch CPU focal in the real loss; CUDA still must
    # prove bridge forward/backward in probe.py. The established standalone
    # MMCV bridge parity receipt is pinned; its focal implementation is unchanged.
    prev_focal=json.loads((fit.HERE/'focal-cpu.log').read_text())
    assert prev_focal['actual_mmdet_wrapper'] and not prev_focal['cuda_initialized']
    assert hung and all(torch.isfinite(z) for z in parts.values())
    opt=torch.optim.AdamW(p,lr=1e-5,betas=(.9,.999),weight_decay=.0001,foreach=False)
    assert not opt.state
    np=dict(m.named_parameters())
    before={k:np[v['witness_param']].detach().clone() for k,v in grads.items()}
    opt.step()
    assert all(not torch.equal(before[k],np[v['witness_param']].detach()) for k,v in grads.items())
    assert all(id(q) not in {id(a) for a in m.backbone.parameters()} for q in opt.state)
    # Optimizer moments materialize lazily only on trainable parameter gradients.
    stage_bytes={k:sum(t.numel()*t.element_size() for v in opt.state.values() for n,t in v.items()
                       if n==k and torch.is_tensor(t)) for k in ('exp_avg','exp_avg_sq','step')}
    opt.zero_grad(set_to_none=True)
    assert all(q.grad is None for q in p)
    freeze.check_immutable(m,before_sig)
    assert frozen_hash(m)==h0 and not torch.cuda.is_initialized()
    for h in handles:h.remove()
    fit.save(Path(__file__).resolve().parent/'frozen-cpu.json',
       dict(status='PASS_CPU_ONLY',official=ident,cuda_initialized=False,cpu_fixture_updates=1,
            cpu_fixture_shape=list(f['inputs'].shape),native_shape=shapes,native_frozen_features=native,
            original_native_neck_input_feature_count=len(native),native_swin_saved_tensors=n_saved[0],actual_fixture_neck_input_dtypes=feeding,
            zero_frozen_gradients=True,frozen_param_buffer_bytes_bit_equal_after_step=True,frozen_state_sha256=h0,
            grad_and_real_updates=grads,optimizer_state_bytes=stage_bytes,parameter_memory=stats,
            bf16_weight_storage_counterfactual=storage,amp_parameter_storage='FP32 original',
            precision_observed=observed,hungarian_calls=len(hung),hungarian_example=hung[0],
            fp32_losses=pfix,loss_dtype=str(loss.dtype),loss=float(loss.detach()),loss_parts=len(parts),
            before_clip_norm=float(norm),operators=dict(CALLS),focal_cpu_path='MMDet CPU fallback; separate pinned bridge parity',pytorch_checkpoint_fixture=cp,
            encoder_checkpoint_outer_layer_calls=len(cp_calls),encoder_checkpoint_real_region_calls=len(cp_region),loader_serial_identity=True,
            seconds=time.monotonic()-t0))
if __name__=='__main__':main()
