"""TX CPU checks: real sampler, analytic pixel ramps and synthetic sidecar resume."""
import io
import json
import os
import torch
from tx_probe import C, A
from spatial import intervention, axes
from train_step import detail_state, detail_checkpoint


def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    fit=C.fit_source()
    data=fit.data()
    rows, flips=A.sampler(data,7001)
    x,t=fit.batch(torch,rows,'cpu',flips)
    changed=0
    for arm in ['W-T','W-S']:
        with intervention(fit,None,arm,7001):
            y,v=fit.batch(torch,rows,'cpu',flips)
        for i,(a,b) in enumerate(zip(t,v)):
            for k in ['labels','orig_size','image_id']:
                assert torch.equal(a[k],b[k])
            if not torch.equal(a['boxes'],b['boxes']):
                assert not torch.equal(x[i],y[i])
                changed+=1
    assert changed>0

    from spatial import warp_batch
    p=(torch.arange(1024)+.5)/1024
    xy=torch.stack(torch.meshgrid(p,p,indexing='xy'))
    box=torch.tensor([[.22,.71,.013,.027]])
    maps=axes(box.double().numpy(),'W-T')
    z,_=warp_batch(xy[None],[dict(boxes=box,image_id=torch.tensor([2]))],'cpu','W-T',7000)
    error=float((torch.stack([z[0,0,0,:],z[0,1,:,0]]) -
                 torch.from_numpy(maps[2]).clamp(p[0],p[-1])).abs().max())
    assert error*1024<.001
    def model():
        return fit.cfg_variant('X','cpu').model
    m=model()
    rng=torch.get_rng_state()
    h,o,e=detail_state(m,'D-T',7000)
    assert torch.equal(rng,torch.get_rng_state())
    u=torch.randn(4,32)
    h.read(u).sum().backward()
    o.step()
    A.typed_ema(torch,list(e.parameters()),list(h.parameters()),.001)
    buf=io.BytesIO()
    torch.save(detail_checkpoint('D-T',7001,(h,o,e)),buf)
    buf.seek(0)
    saved=torch.load(buf,map_location='cpu',weights_only=True)
    h2,o2,e2=detail_state(model(),'D-T',7001,saved)
    assert torch.equal(h.read(u),h2.read(u)) and torch.equal(e.read(u),e2.read(u))
    for net,opt in [(h,o),(h2,o2)]:
        opt.zero_grad(set_to_none=True)
        net.read(u).square().sum().backward()
        opt.step()
    assert torch.equal(h.read(u),h2.read(u))
    return dict(real_changed_views=changed, synthetic_ramp_error_pixels=1024*error,
                synthetic_detail_resume=True, slots=len(o2.state), cuda_initialized=torch.cuda.is_initialized())


if __name__=='__main__':
    print(json.dumps(check()))
