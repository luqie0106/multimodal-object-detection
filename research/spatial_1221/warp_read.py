"""Check train-time exposure on frozen E10 EMA, GT-guided diagnostic only."""
import hashlib
import json
import os
import time
import resource
import sys
from pathlib import Path

import torch
import numpy as np
from tx_probe import C, R
from spatial import axes, transport, small, warp_batch

sys.path.insert(1,str(R/'astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
import census


def choose(data):
    groups = census.load('S')['scene_groups']
    used, rows = set(), []
    for im, gt in sorted(data,key=lambda z:hashlib.sha256(z[0]['file_name'].encode()).digest()):
        s = groups[Path(im['file_name']).stem]
        if s in used or small(np.array(gt)[:,1:]).sum()<3:
            continue
        rows.append((im,gt))
        used.add(s)
        if len(rows)==16:
            return rows
    raise ValueError('insufficient scenes')


@torch.no_grad()
def probe():
    fit=C.fit_source()
    data=choose(fit.data())
    cfg=fit.cfg_variant('X','cpu')
    z,_=C.load_verified(torch,C.R.INIT,C.R.INIT_SHA,7000)
    m=cfg.model
    m.load_state_dict(z['ema']['module'],strict=True)
    m.eval()
    del z
    ledger=[]
    for j in range(0,len(data),2):
        rows=data[j:j+2]
        x,t=fit.batch(torch,rows,'cpu')
        for arm in ['O','W-S','W-T']:
            inputs=x.clone()
            if arm!='O':
                # Per image use the epoch parity in which this GT-conditioned view is presented.
                for i in range(len(t)):
                    n=7000+700*(int(t[i]['image_id'])%2)
                    warp_batch(inputs[i:i+1],[t[i].copy()],'cpu',arm,n)
            outputs=m(inputs)
            boxes=outputs['pred_boxes'].float().numpy()
            score, cls=outputs['pred_logits'].float().sigmoid().max(-1)
            for i,u in enumerate(t):
                b=u['boxes'].double().numpy()
                labels=u['labels'].numpy()
                p=boxes[i].astype(float)
                if arm!='O':
                    p=transport(p,axes(b,arm),reverse=True)
                geo=census.iou(census.xy(b),census.xy(p).clip(0,1))
                mask=(labels[:,None]==cls[i].numpy()) & (score[i].numpy()>=.10)
                hit=(geo*mask).max(1)
                if arm=='O':
                    ledger.append(dict(small=small(b),labels=labels,O=hit))
                else:
                    ledger[j+i][arm]=hit
    def stats(flag):
        bins={}
        for cutoff in (.50,.75,.90):
            for arm in ['O','W-S','W-T']:
                delta=[]
                hits=gain=lost=0
                for obj in ledger:
                    inc=obj['small']==flag
                    original=obj['O'][inc]>=cutoff
                    a=obj[arm][inc]>=cutoff
                    hits+=int(a.sum())
                    gain+=int((a&~original).sum())
                    lost+=int((original&~a).sum())
                    delta.append(int(a.sum()-original.sum()))
                bins[f'{arm}_{cutoff}']=dict(hits=hits,gain=gain,lost=lost,
                    scenes_up=sum(v>0 for v in delta),scenes_down=sum(v<0 for v in delta))
        bins['n']=sum(int((u['small']==flag).sum()) for u in ledger)
        bins['classes']=len(set(np.concatenate([u['labels'][u['small']==flag] for u in ledger])))
        return bins
    return dict(small=stats(True),other=stats(False),scenes=len(ledger))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    start=time.monotonic()
    result=probe()
    result.update(elapsed_s=time.monotonic()-start,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  cuda_initialized=torch.cuda.is_initialized())
    print(json.dumps(result,allow_nan=False))
