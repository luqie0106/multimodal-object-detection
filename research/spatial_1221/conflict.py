"""Inspect actual final score-head supervision of replay sources and copies."""
import json
import os
import resource
import time
from collections import Counter

import torch
from torch.nn import functional as F

from tx_probe import A, C
from spatial import intervention


def measure(model, fit, criterion, rows, flips, arm, n):
    saved = {}
    def decoder(mod,args,kw):
        saved['inputs'] = args[1]
    def linear(mod,args,out):
        saved['h'] = args[0].detach()
        saved['logits'] = out
    def matcher(mod,args,out):
        if 'match' not in saved:
            saved['match'] = out['indices']
    with intervention(fit,model,arm,n):
        handles = [model.decoder.decoder.register_forward_pre_hook(decoder,with_kwargs=True),
                   model.decoder.dec_score_head[-1].register_forward_hook(linear),
                   criterion.matcher.register_forward_hook(matcher)]
        try:
            x,t=fit.batch(torch,rows,'cpu',flips)
            y=model(x,t)
            losses=criterion(fit.fp32(y,torch),t)
        finally:
            for h in handles:
                h.remove()
    # Only final classification. No auxiliary layer, DDF, bbox or mask terms.
    key,=[k for k in losses if k in ('loss_mal','loss_vfl','loss_focal')]
    dnkey=key+'_dn_'+str(len(y['dn_outputs'])-1)
    g=torch.autograd.grad(losses[key]+losses[dnkey],saved['logits'])[0]
    h=saved['h']
    nd=y['dn_meta']['dn_num_split'][0]
    totals=Counter()
    for i,target in enumerate(t):
        pos=y['dn_meta']['dn_positive_idx'][i]
        q=saved['inputs'][i].detach()
        # The copied 256-D vectors are exactly equal at decoder entry.
        same=(q[pos,None,:]==q[None,nd:,:]).all(-1)
        assert same.sum(1).max()<=1
        j,src=torch.where(same)
        dst=pos[j]
        gt=j%len(target['boxes'])
        cls=target['labels'][gt]
        owner=torch.full((300,),-1,dtype=torch.long)
        a,b=saved['match'][i]
        owner[a]=b
        s=nd+src
        sim=F.cosine_similarity(h[i,s],h[i,dst])
        gm=g[i,s,cls]
        gd=g[i,dst,cls]
        for name,mask in [('own',owner[src]==gt),('bg',owner[src]<0),
                          ('other',(owner[src]>=0)&(owner[src]!=gt))]:
            totals[name]=int(mask.sum())+totals[name]
            totals[name+'_opposed']+=int(((gm*gd*sim<0)&mask).sum())
            totals[name+'_cos_sum']+=float(sim[mask].sum())
            totals[name+'_src_abs']+=float(gm[mask].abs().sum())
            totals[name+'_copy_abs']+=float(gd[mask].abs().sum())
            totals[name+'_src_high']+=int(((y['pred_logits'][i,src,cls].detach().sigmoid()>=.1)&mask).sum())
        # Aggregate gradient of the same linear weight from all main class terms
        # vs only the replayed positions. Sum per batch, not across different updates.
        if i==0:
            gm_all=g[:,nd:].reshape(-1,12).T@h[:,nd:].reshape(-1,256)
            gd_copy=torch.zeros_like(gm_all)
        gd_copy+=g[i,dst].T@h[i,dst]
    return key, totals, [float(F.cosine_similarity(gm_all.flatten(),gd_copy.flatten(),dim=0)),
                         float(gd_copy.norm()/gm_all.norm())]


if __name__=='__main__':
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    start=time.monotonic()
    fit=C.fit_source()
    data=fit.data()
    z,_=C.load_verified(torch,C.R.INIT,C.R.INIT_SHA,7000)
    cfg=fit.cfg_variant('X','cpu')
    model=cfg.model
    model.load_state_dict(z['model'],strict=True)
    fit.set_modes(model)
    model.requires_grad_(False)
    model.decoder.dec_score_head[-1].requires_grad_(True)
    crit=cfg.criterion.train()
    torch.set_rng_state(z['rng']['cpu'])
    summary=Counter()
    pairs=[]
    for n in range(7012,7016):
        key,counts,values=measure(model,fit,crit,*A.sampler(data,n),'Q-T',n)
        summary.update(counts)
        pairs.append(values)
    print(json.dumps(dict(totals=summary,main_copy_cosine_normratio=pairs,key=key,
        seconds=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cuda_initialized=torch.cuda.is_initialized()),allow_nan=False))
