import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
from collections import defaultdict
import numpy as np
import r14_astra_research as R
import r18_score as C
from r9_cpu.util import arr,iou_matrix
from r4b_evaluate import rank_diagnostics,scene_resamples
from r9_validate_cpu import weighted_metrics
D=Path('runs/ops/r18-jobs/r18-night-01/cascade-train/validation-epoch026'); O=Path('runs/val/mmd-r22-codex-cascade-add-w2')
d=R.load(members=False); base=R.unpack(R.read('runs/val/mmd-r22-codex/predictions/V10.json.gz')); added=R.unpack(R.read(O/'prediction.json.gz')); banks={k:C.read_candidate_rows(D/C.EXPORTS[k]['file'],d['stems'],k) for k in ('native','fusion','raw')}
metrics={k:R.metrics(d['truth'],{s: b[s][:100] for s in d['stems']}) for k,b in banks.items() if k!='raw'}
thresholds=[.5,.75,.9,.95]; cover=defaultdict(lambda:np.zeros(4,int)); counts={k:sum(map(len,b.values())) for k,b in banks.items()};counts['V10']=sum(map(len,base.values()))
for s in d['stems']:
 gt=d['truth'][s];c,x,_=arr(gt); vals={}
 for k,b in {**banks,'V10':base}.items():
  pc,px,_=arr(b[s]); m=iou_matrix(x,px)*(c[:,None]==pc[None,:]); vals[k]=m.max(axis=1) if len(px) else np.zeros(len(gt));cover[k]+=np.array([(vals[k]>=t).sum() for t in thresholds])
 for k in banks: cover[k+'_only_vs_V10']+=np.array([((vals[k]>=t)&(vals['V10']<t)).sum() for t in thresholds])
scene=R.read(d['index']['h600']['scene_groups']['path'])['scene_groups'];blocks=defaultdict(list)
for i,s in enumerate(d['stems']):blocks[scene[s]].append(i)
groups=sorted(blocks); weights=[np.ones(len(d['stems']),int),*scene_resamples([blocks[g] for g in groups],len(d['stems']),300)];tables={}
for n,b in [('V10',base),('add',added)]:
 rank,cnt,_=rank_diagnostics(d['truth'],b,d['dims']);tables[n]=weighted_metrics(rank,cnt,weights)
delta=100*(tables['add']-tables['V10']); stats={k:{'delta_pp':float(delta[0,i]),'ci95_pp':np.quantile(delta[1:,i],[.025,.975]),'positive_fraction':float((delta[1:,i]>0).mean())} for i,k in enumerate(R.KEYS)}
R.save(O/'analysis.json',{'single_top100_metrics':metrics,'candidate_counts':counts,'coverage':dict(cover),'thresholds':thresholds,'coverage_interpretation':'per GT max same-class IoU; unequal candidate counts; not one-to-one or AP','paired_bootstrap':stats,'scene_count':len(groups),'draws':300,'seed':20261124,'source_sha256':R.sha(__file__)})
print('completed',stats,flush=True)
