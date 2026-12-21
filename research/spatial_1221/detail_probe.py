"""Check the isolated adapter gradient on the full TX H2 graph, no backbone update."""
import json
import os
import resource
import time
import torch
from tx_probe import A, C
from detail import Detail


def test():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    start=time.monotonic()
    fit=C.fit_source()
    z,_=C.load_verified(torch,C.R.INIT,C.R.INIT_SHA,7000)
    cfg=fit.cfg_variant('X','cpu')
    model=cfg.model
    model.load_state_dict(z['model'],strict=True)
    model.requires_grad_(False)
    fit.set_modes(model)
    criterion=cfg.criterion.train()
    rows, flips=A.sampler(fit.data(),7000)
    x, targets=fit.batch(torch,rows,'cpu',flips)
    rng=z['rng']['cpu']
    del z
    torch.set_rng_state(rng)
    with torch.no_grad():
        base=model(x,targets)
    result={}
    for key in ('coarse','fine'):
        torch.manual_seed(46)
        adapter=Detail(key=='fine')
        opt=torch.optim.AdamW(adapter.parameters(),lr=2.e-6,weight_decay=.01)
        handles=adapter.attach(model)
        torch.set_rng_state(rng)
        y=model(x,targets)
        assert all(torch.equal(y[k],base[k]) for k in ('pred_logits','pred_boxes','pred_corners'))
        loss=sum(criterion(fit.fp32(y,torch),targets).values())
        if not torch.isfinite(loss):
            raise FloatingPointError('loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),.1,error_if_nonfinite=True)
        assert norm>0
        opt.step()
        update=float(adapter.read[-1].weight.detach().abs().max())
        assert update>0
        for handle in handles:
            handle.remove()
        result[key]=dict(loss=float(loss.detach()), adapter_norm=float(norm), max_update=update,
                         original_output_equal=True, params=sum(p.numel() for p in adapter.parameters()))
        del y,loss
    result.update(seconds=time.monotonic()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  cuda_initialized=torch.cuda.is_initialized(), base_frozen=True)
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    test()
