"""One real GPU-equivalent b2 optimizer update + typed EMA on CPU, no eval."""
import os,json,torch
import fit,train
assert os.getenv('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1)
torch.manual_seed(fit.SEED)
expected=json.loads((fit.HERE/'cpu-admission.json').read_text())['parent_sha256']
cfg,m,r=fit.make(torch,'M','cpu',expected)
fit.set_modes(m)
batch_rows=fit.data()[:2]
rng=[False,False]
bn=next(n for n in m.modules() if isinstance(n,torch.nn.modules.batchnorm._BatchNorm))
bn0=bn.running_var.clone();n0=bn.num_batches_tracked.clone()
opt=torch.optim.AdamW(fit.groups(m,'M'))
names,live=zip(*m.named_parameters())
before=[p.detach().clone() for p in live]
ema=[p.clone() for p in before]
scalar=[n for n,p in zip(names,live) if not p.is_floating_point()]
assert 'decoder.reg_scale' in scalar,scalar
loss,norm=fit.exact_step(torch,m,cfg.criterion,opt,batch_rows,'cpu',2,rng,validate=True)
assert torch.equal(bn.running_var,bn0) and torch.equal(bn.num_batches_tracked,n0)
assert any(not torch.equal(e,p) for e,p,k in zip(before,live,names) if k.startswith('backbone.') and p.requires_grad)
blend=.9
train.ema_tick(torch,ema,live,blend)
for k,e,p,o in zip(names,ema,live,before):
    if p.is_floating_point():
        # Same recurrence as official EMA when supplied the frozen prior blend.
        torch.testing.assert_close(e,o*(1-blend)+p.detach()*blend,atol=3e-7,rtol=1e-5)
    else:
        assert torch.equal(e,p) and e.dtype==p.dtype,k
# Exercise integer and Boolean copies even where the real underlying native
# scalar is a fixed geometric constant and frozen BN leaves counters unchanged.
c=torch.tensor(7,dtype=torch.long);d=torch.tensor(False)
train.ema_tick(torch,[c,d],[torch.tensor(105),torch.tensor(True)],.9)
assert c.item()==105 and d.item()
assert not torch.cuda.is_initialized()
print(json.dumps(dict(loss=loss,norm=norm,native_nonfloat_parameters=scalar,
     integer_copy=True,boolean_copy=True,bn_eval_buffers_exact=True,
     variant='M',batch=len(batch_rows),image_ids=[z[0]['id'] for z in batch_rows],
     optimizer_update=True,parent_sha256=r['source_parent_sha256'],cuda_initialized=False)))
