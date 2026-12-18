"""Supplement held-out score with exact fixed-arm GT match counts; no new AP recompute."""
import gzip,hashlib,json,os,sys,time
from pathlib import Path
from train_open_set_v2_score import _official, _targets, _boxes, _tp
from e05_competition_eval import top_predictions
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
t=time.monotonic();c=time.process_time()
old=Path('runs/research/v2-train1400-stage-t-dref-reader-20261219a')
score=Path('runs/research/v2-train1400-stage-t-score-only-index-20261219a')
with (score/'complete.json').open() as f:r=json.load(f)
p=score/'result/H_results.json'
assert r['outcome']=='COMPLETE' and hashlib.sha256(p.read_bytes()).hexdigest()==r['output_sha256']
with p.open() as f:fp=json.load(f)
with (old/'run_plan.json').open() as f:plan=json.load(f)
h,meta,ids=_official(plan['splits']['H'],'H');gt=_targets(h,meta,ids)
with gzip.open(old/'result/H_predictions.json.gz','rt') as f:ds=json.load(f)
count={}
for pool in ('P2E2','P13E2'):
 count[pool]={};pp=ds[pool]
 win={arm:_tp(gt,{s:top_predictions(_boxes(pp[arm][s])) for s in ids})
      for arm in ('REF_original','REF_endpoint','A_to_B','B_only','A_to_B_perm_infer')}
 for baseline in ('REF_original','REF_endpoint'):
  related={}
  for arm,ar in win.items():
   if arm==baseline: continue
   related[arm]={cut:dict(old=len(base),current=len(ar[cut]),retained=len(base.keys()&ar[cut].keys()),
          rescued=len(ar[cut].keys()-base.keys()),damaged=len(base.keys()-ar[cut].keys()))
        for cut,base in win[baseline].items()}
  count[pool][baseline]=related
brief={q:{g:{a:dict(mAP=100*m['mAP50-95'],AP50=100*m['mAP50'],AP75=100*m['by_iou']['0.75'],
              AP90=100*m['by_iou']['0.90'],AP95=100*m['by_iou']['0.95']) for a,m in arms.items()}
          for g,arms in groups.items()} for q,groups in fp['stats'].items()}
print(json.dumps(dict(output_sha256=r['output_sha256'],stats_pp=brief,gt_match_ledger_h600=count,
      cpu_core_s=time.process_time()-c,wall_s=time.monotonic()-t),indent=2,allow_nan=False))
