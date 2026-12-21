"""Import into an isolated, authorized continuation. No CLI, GPU launch or file writes."""
import copy
import math
import torch

from spatial import intervention
from detail import Detail


def detail_state(model, arm, completed, saved=None):
    """Install once after base restore. Keep state outside the stock H2 state_dict."""
    if arm not in ('D-S','D-T'):
        raise ValueError(arm)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(46)
        head = Detail(arm=='D-T')
    head.to(next(model.parameters()).device)
    ema = copy.deepcopy(head).requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.01)
    if saved is not None:
        if (saved['arm'], saved['step']) != (arm, completed):
            raise ValueError('mismatched detail state')
        head.load_state_dict(saved['head'])
        ema.load_state_dict(saved['ema'])
        opt.load_state_dict(saved['optimizer'])
    elif completed!=7000:
        raise ValueError('missing detail state')
    head.attach(model)
    return head, opt, ema


def detail_checkpoint(arm, completed, detail):
    head, opt, ema = detail
    return dict(arm=arm, step=completed, head=head.state_dict(), ema=ema.state_dict(),
                optimizer=opt.state_dict())


def update(A, fit, model, criterion, opt, ema, dataset, arm, n, detail=None, stats=None):
    """n is the absolute number of completed updates. Call only under the parent contract."""
    rows, flips = A.sampler(dataset,n)
    dev = next(model.parameters()).device.type
    for g in opt.param_groups:
        g['lr'] = g['base_lr']*A.lr_scale(n)
    blend = 1-min(.999,(1+n)/(10+n))
    if arm in ('D-T','D-S'):
        head, ho, hema = detail
        if head.fine != (arm=='D-T'):
            raise ValueError('wrong detail branch')
        u = n-7000
        lr = (2e-6*(u+1) if u<100 else
              2e-5+9e-5*(1+math.cos(math.pi*min(1.,(u-99)/1300))))
        ho.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        ho.zero_grad(set_to_none=True)
        loss = fit.train_micro(torch,model,criterion,rows,dev,flips,1,validate=n%700==0)
        clip = torch.nn.utils.clip_grad_norm_
        gn = clip(model.parameters(),.1,error_if_nonfinite=True)
        hg = clip(head.parameters(),.1,error_if_nonfinite=True)
        if not gn>0 or not hg>0:
            raise FloatingPointError('no effective gradient')
        opt.step()
        ho.step()
        A.typed_ema(torch,list(hema.parameters()),list(head.parameters()),blend)
    else:
        if detail is not None:
            raise ValueError('unexpected detail branch')
        with intervention(fit,model,arm,n,stats):
            loss, gn = fit.exact_step(torch,model,criterion,opt,rows,dev,2,flips,validate=n%700==0)
    A.typed_ema(torch,ema,list(model.parameters()),blend)
    return loss, float(gn)
