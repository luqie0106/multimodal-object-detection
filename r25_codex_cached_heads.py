"""Read-only R24 cache/weight audit and CPU head inference on Tianxuan."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import time
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import generalized_box_iou_loss
from r24_data import read, save, sha, unpack
from r24_refine import FeatureRows, batches
from r24_model import Head, corrected
from r25_codex_diagnostics import rank_summary, summary, corr, case, load_head
from r9_cpu.util import iou_matrix

torch.set_num_threads(2)
root=Path('runs/research/r25-codex');root.mkdir(parents=True,exist_ok=True)
start=time.monotonic();cfg=read('mmd_r24.json');data=Path(cfg['cache_root'])/'data';m=read(data/'manifest.json')
truth=unpack(read(data/'truth.json.gz'))
audit=dict(data_sha256=sha(data/'manifest.json'),backbone_sha256=sha(cfg['weight_path']),sources={k:sha(k) for k in ('r24_data.py','r24_model.py','r24_refine.py')},features={},cpu=True)
assert audit['backbone_sha256']==cfg['weight_sha256']
results={}
for arch in 'AB':
    record=read(f'runs/val/mmd-r24-{arch.lower()}/features.json');cache=Path(record['path']);index=read(cache/'index.json')
    assert sha(cache/'index.json')==record['index_sha256']
    assert index['identity']['weight_sha256']==cfg['weight_sha256']
    assert index['identity']['data_sha256']==audit['data_sha256']
    audit['features'][arch]=dict(index_sha256=sha(cache/'index.json'),identity=index['identity'],bytes=sum(s['bytes'] for s in index['shards'].values()),seconds=sum(s['seconds'] for s in index['shards'].values()))
    for part in ('val','holdout') if arch=='A' else ('val',):
        quality=[]
        stems=m['holdout'] if part=='holdout' else [s for s in m['train'] if m['partition'][s]=='val']
        for s in stems:
            assert sha(data/'records'/(s+'.json'))==m['record_sha256'][s]
            assert sha(cache/(s+'.pt'))==index['shards'][s]['sha256']
            for r in read(data/'records'/(s+'.json')):
                if part=='val':q=np.array(r['quality'])
                else:
                    o=np.array(r['options']);gx=np.array([b.xyxy for b in truth[s] if b.category==r['category']]).reshape(-1,4)
                    iq=iou_matrix(o[:1],gx)[0]
                    q=iou_matrix(o,gx[iq.argmax():iq.argmax()+1])[:,0] if len(iq) and iq.max()>0 else np.zeros(len(o))
                quality.append(q)
        entry={}
        for mode in ('G','I','GI','GI-shuffle'):
            h,state=load_head(arch,mode);ds=FeatureRows(cache,m,part,mode,23)
            scores=[];res=[];desired=[];sl_sum=0;gi_sum=0;zero_sum=0;zero_sl_sum=0;n=0
            with torch.no_grad():
                for b in batches(ds,256,'cpu'):
                    raw=h(b['visual'],b['geo']);n+=len(raw)
                    if arch=='A':
                        scores.extend([s[:int(mask.sum())] for s,mask in zip(raw.sigmoid().mean(-1).numpy(),b['mask'])])
                    else:
                        a=b['options'][:,0];t=b['target'];wh=(a[:,2:]-a[:,:2]).repeat(1,2);pos=b['positive'];xy,_=corrected(a,raw,cfg)
                        d=(t-a)/wh;clipped=d.clamp(-.1,.1);clipped=torch.where(pos[:,None],clipped,torch.zeros_like(clipped))
                        sl_sum+=float(torch.nn.functional.smooth_l1_loss(torch.tanh(raw)*.1,clipped,reduction='sum')/4)
                        zero_sl_sum+=float(torch.nn.functional.smooth_l1_loss(torch.zeros_like(raw),clipped,reduction='sum')/4)
                        gi_sum+=float(generalized_box_iou_loss(xy[pos],t[pos],reduction='sum'));zero_sum+=float(generalized_box_iou_loss(a[pos],t[pos],reduction='sum'))
                        res.append(((xy-a)/wh)[pos].numpy());desired.append(d[pos].numpy())
            if arch=='A':
                entry[mode]=rank_summary(scores,quality)
                matched=np.array([q[0]>=.5 for q in quality]);entry[mode]['matched']=rank_summary([s for s,k in zip(scores,matched) if k],[q for q,k in zip(quality,matched) if k])
                actual=unpack(read(case(arch,mode)/'predictions.json.gz')) if part=='holdout' else None
                if actual:
                    c=0;mismatch=0
                    for s in stems:
                        for r,b in zip(read(data/'records'/(s+'.json')),actual[s]):
                            xy=np.array(r['options'],np.float32)[np.argmax(scores[c])];c+=1
                            mismatch+=int(not np.array_equal(xy,np.array(b.xyxy,np.float32)))
                    entry[mode]['cpu_vs_saved_coordinate_mismatches']=mismatch
            else:
                r=np.concatenate(res);d=np.concatenate(desired);mask=abs(d)>1e-4
                entry[mode]=dict(n=n,positives=len(r),smooth=sl_sum/n,giou=gi_sum/n,total=(sl_sum+gi_sum)/n,
                                 zero_total=(zero_sl_sum+zero_sum)/n,zero_giou=zero_sum/n,
                                 pred_abs=summary(abs(r)),required_abs=summary(abs(d)),corr=corr(r,d),
                                 direction=float((np.sign(r[mask])==np.sign(d[mask])).mean()))
            print(arch,part,mode,'done',flush=True)
        results[arch+'-'+part]=entry
        save(root/'cached_heads.json',results)
save(root/'remote_cache_audit.json',audit)
save(root/'cached_run.json',dict(seconds=time.monotonic()-start,exit_code=0,source_sha256=sha(__file__),torch=torch.__version__))
