"""Measure three retained auxiliary training boundaries without replaying a batch."""
from pathlib import Path
import math,hashlib,json,os,statistics,sys,time
D=Path.home()/'.local/share/mmd-q-ssd-20261221/D-spatial-20261221';W=D.parent/'d-retro-20261222'
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def j(p):return json.loads(p.read_bytes())
def rms(x):return float(x.double().square().mean().sqrt())
ans={}
for a in ('D-T','D-S'):
    o=D/'formal'/a; ds={}
    e0=None
    for n in (7032,7700,8400):
        v=o/'checkpoints'/f'step-{n}';p=v/'detail.pt';h=j(v/'verified.json');q=j(v/'written.json')
        assert sha(p)==h['sha'][1] and q['pid']!=h['pid']
        z=torch.load(p,map_location='cpu',weights_only=True)
        assert z['step']==n and z['ema_updates']==n and z['arm']==a and all(int(y['step'])==n-7000 for y in z['optimizer']['state'].values())
        e=z['ema']['read.3.weight'];x=z['head']['read.3.weight'];eb=z['ema']['read.3.bias']
        ds[str(n)]=dict(weights_rms=rms(x),ema_weights_rms=rms(e),ema_bias_rms=rms(eb),ema_max_abs=float(e.abs().max()),
            param_ema_gap_rms=rms(x-e),successes=n-7000,aux_lr=z['schedule']['lr'],phase_max_reserved_GiB=q['reserved']/2**30,
            ema_drift_from_previous=rms(e-e0) if e0 is not None else None)
        e0=e
    logs={}
    for p in sorted(o.glob('updates-*.jsonl')):
        for line in p.open():
            z=json.loads(line);logs[z['step']]=z
    assert len(logs)==1400 and set(logs)==set(range(7001,8401))
    bands=[]
    for ab in ((7001,7032),(7033,7700),(7701,8400)):
        z=[logs[i] for i in range(ab[0],ab[1]+1)];bands.append(dict(window=list(ab),loss_median=statistics.median(q['loss'] for q in z),
            main_grad_median=statistics.median(q['main_gradient'] for q in z),median_s=statistics.median(q['time_s'] for q in z)))
    e=j(o/'complete.json')
    ans[a]=dict(aux_steps=ds,logs=bands,joined_inference_calls=e['eval_aux_ema_proof']['calls'],inference_max_hidden_residual=e['eval_aux_ema_proof']['max_delta'],
        inference_actual_wall_s=e['export_wall_s'])
assert not torch.cuda.is_initialized()
out=dict(outcome='D_AUX_CHECKPOINT_TRAJECTORY_ACTUAL',arms=ans,
   interpretation='Last linear projection was zero-initialized. Norms measure actual adaptation, not AP attribution. Gradient history is only main norm; auxiliary optimizer moments and accepted first-step changes are separate evidence.',
   no_gpu=True,no_h600_labels=True)
p=W/'aux-audit.json'
with p.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
print(p,sha(p),flush=True)
