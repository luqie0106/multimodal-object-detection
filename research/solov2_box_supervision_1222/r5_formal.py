"""Production entry wrappers: authentic readback at 32 and an empirical cost projection before continuing."""
import sys,os,time,json,statistics
from pathlib import Path as P
import solo
src=P(__file__).resolve().parent;job=src.parent/'formal-v4';start=time.monotonic();orig=solo.save
def save(path,env,order,step,device,used):
 r=orig(path,env,order,step,device,used)
 if step==32 and device=='cuda':
  before=solo.signature(env);order2,step2=solo.load(path,env,device)
  assert before==solo.signature(env) and order==order2 and step==step2
  logs=[json.loads(v) for v in (path.parent/'train-progress.jsonl').read_text().splitlines()][-32:]
  assert len(logs)==32 and logs[-1]['step']==32
  speeds=[v['seconds'] for v in logs[1:]]; gpu_s=time.monotonic()-start;ave=statistics.mean(speeds);project=gpu_s+668*ave+7*60+7*5
  data=dict(updates=step,cuda_restored=True,weights_and_ema_exact=True,actual_reserved_B=max(v['reserved'] for v in logs),elapsed_s=gpu_s,measured_mean_batch_s=ave,remaining_training_s=668*ave,project_including_600_exports_s=project,estimate_basis='steady training mean since first batch plus 7min shared four-readout H600 and seven checkpoint allowances of 5s',source=solo.sha(P(__file__)))
  solo.write(path.parent/'first32-cost.json',data)
  if project>1800:
   # Notice/stop only after the standard independent publication of this step and proof.
   global pending;pending=True
 return r
pending=False
solo.save=save
write0=solo.write
def write(p,x):
 write0(p,x)
 if pending and p.name=='step-0032.json':
  raise RuntimeError('STOP_AT_VALID_STEP32_ESTIMATE_ABOVE_30MIN: explicit budget decision needed; immutable checkpoint+receipt retained.')
solo.write=write
if __name__=='__main__':solo.main()
