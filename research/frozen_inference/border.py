"""Descriptive full-image border strata from completed B predictions; no fusion replay."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,sys,time
from pathlib import Path
import numpy as np
R=Path('/home/luqie/projects/mmd');sys.path[:0]=[str(R),str(R/'runs/ops/spatial-edge-20261207/inputs/source')]
import r15_score as P
import r38_r39_evaluate as E
from research.r45 import evaluate as Ev
O=R/'runs/ops/frozen-inference-20261211'
start=time.monotonic();cpu=time.process_time()
spec=P.read(R/'mmd_r38_r39_v16.json');stems=[p.stem for p in Ev.validation_images(Ev.checked(R,spec['manifest']),R)];truth,_=E.truth_inputs(R,spec,stems)
border=[]
for s,gt in truth.items():
    if any(min(b.xyxy[0],b.xyxy[1],1-b.xyxy[2],1-b.xyxy[3])<8/1024 for b in gt):border.append(s)
banks={'control':E.unpack(P.read(R/'runs/ops/flip-tta-20261211/h600/P13-hflip/predictions.json.gz')),'shift':E.unpack(P.read(O/'B-score/strong-three-C3-views.json.gz'))}
result={}
for name,ss in [('images_with_border_GT',border),('images_without_border_GT',[s for s in stems if s not in set(border)])]:
    result[name]=dict(images=len(ss),metrics={})
    if ss:
        for n,b in banks.items():
            met=E.metrics({s:truth[s] for s in ss},{s:b[s] for s in ss})
            result[name]['metrics'][n]={k:met[k] for k in ('mAP50-95','AP50','AP75','AP90','AP95')}
result.update(border_definition='Any GT within outer 8 pixels of the 1024 canvas; full images, all GT and predictions retained in each stratum.',wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,exit_code=0)
(O/'B-border.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
