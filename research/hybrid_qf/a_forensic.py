"""Fixed causal diagnostics, not a search or a new AP candidate."""
import gzip
import json
import os
import sys
import time
import torch
import numpy as np
from collections import Counter

from stage_a import ROOT,JOB,build,cached,tobox,score_competition,build_gt,sha
from production_link import P13,P13_SHA,bind_frame
from residual import Residual,overlaps,select,label

def brief(results):
    return {k:{'map':100*v['mAP50-95'],'50':100*v['mAP50'],'90':100*v['by_iou']['0.90'],
        '95':100*v['by_iou']['0.95']} for k,v in results.items()}

def diagnose(mode):
    t=time.monotonic();c=time.process_time()
    h=cached('H')
    result=JOB.parent/'hybrid-qf-a-20261218a/result'
    head=Residual()
    head.load_state_dict(torch.load(result/'relation.pth',weights_only=True))
    head.eval()
    old=json.loads((result/'frozen-predictions.json').read_text()) if mode=='three' else None
    if mode=='mature':
        assert sha(P13)==P13_SHA
        with gzip.open(P13,'rt') as f:refs=json.load(f)
    truth=tobox({k:[r+[1.] for r in w] for k,w in build_gt()['H'].items()})
    banks={name:{} for name in ('base','actual','rank_only_all_base','gate_only_base','retained_base_original_rank','final_set_original_rank')}
    count=Counter();dist={m:[] for m in ('base_orig','base_new','native_orig','native_new','final_base','final_native')}
    before=[];after=[]
    with torch.no_grad():
        for k in h[0]:
            part=[d[k] for d in h]
            f=build(part) if mode=='three' else bind_frame(refs[k],part)
            a=f.anchor
            base=f.rows[:a]
            rows=torch.tensor(f.rows,dtype=torch.double)
            z,g,d,anchor=head(f,'cpu')
            s=z.sigmoid().cpu()
            eligible=torch.where(anchor,g>=0,g>0)&(s>=.001)
            ix=torch.where(eligible)[0];ix=ix[torch.argsort(s[ix],descending=True,stable=True)]
            ov=overlaps(rows[:,1:5],rows[:,1:5]);keep=[]
            for i in ix.tolist():
                if keep:
                    hit=(ov[i,keep]>.70)|((ov[i,keep]>.50)&bool(d[i]>0))
                    if bool((hit&(rows[keep,0]==rows[i,0])).any()):continue
                keep.append(i)
                if len(keep)==100:break
            actual=[f.rows[i][:5]+[float(s[i])] for i in keep]
            prod=select(head,f)
            assert prod==actual
            if old:
                assert old['base'][k]==base
                ref=old['pred'][k]
                count['cpu_gpu_identity_agreement_images']+=int([x[:5] for x in ref]==[x[:5] for x in actual])
                count['cpu_gpu_row_count_delta_abs']+=abs(len(ref)-len(actual))
            count['baseline']+=a
            count['base_gate_reject']+=int((g[:a]<0).sum())
            count['native_gate_pass']+=int((g[a:]>0).sum())
            count['baseline_final']+=sum(i<a for i in keep)
            count['native_final']+=sum(i>=a for i in keep)
            count['final_lt100_images']+=int(len(keep)<100)
            count['final']+=len(keep)
            kk=torch.as_tensor(keep,dtype=torch.long)
            zov=ov[kk][:,kk]; cc=rows[kk,0]
            count['overlap50_70_same_class_pairs']+=int(torch.triu((zov>.50)&(zov<=.70)&(cc[:,None]==cc[None,:]),1).sum())
            before.extend(rows[:a,5].tolist());after.extend(s[:a].tolist())
            for key,v in (('base_orig',rows[:a,5]),('base_new',s[:a]),('native_orig',rows[a:,5]),('native_new',s[a:]),
                          ('final_base',s[[i for i in keep if i<a]]),('final_native',s[[i for i in keep if i>=a]])):
                dist[key].extend(v.tolist())
            banks['base'][k]=base
            banks['actual'][k]=actual
            banks['rank_only_all_base'][k]=[r[:5]+[float(s[i])] for i,r in enumerate(base)]
            banks['gate_only_base'][k]=[r for i,r in enumerate(base) if eligible[i]]
            sel=[i for i in keep if i<a]
            banks['retained_base_original_rank'][k]=[f.rows[i] for i in sel]
            banks['final_set_original_rank'][k]=[f.rows[i] for i in keep]
    ap=brief({k:score_competition(truth,tobox(v)) for k,v in banks.items()})
    from scipy.stats import spearmanr
    print(json.dumps(dict(mode=mode,ap=ap,counts=dict(count),same_box_rank_spearman=float(spearmanr(before,after).statistic),
      score_quantiles={k:list(np.quantile(v,[.1,.5,.9])) if v else [] for k,v in dist.items()},
      cpu_s=time.process_time()-c,wall_s=time.monotonic()-t)),flush=True)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    diagnose(sys.argv[1])
