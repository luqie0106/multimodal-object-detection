"""TX only: one CPU interface check. No validation / no GPU / no saved weights."""
import os, sys, json, resource, random, time
from pathlib import Path
from types import SimpleNamespace
assert os.environ['CUDA_VISIBLE_DEVICES']==''
base=Path.home()/'projects/mmd/runs/research/ecdet_x_migration_20261209'
sys.path.insert(0,str(base/'source-guarded-04/ecdetseg'))
import numpy as np
import torch
from engine.core import YAMLConfig
from pretrained_init import initialize_fresh_solver
from dense1400 import attach,native_ema
start=time.time()
torch.set_num_threads(1)
torch.manual_seed(46)
np.random.seed(46)
random.seed(46)
cfg=YAMLConfig(str(base/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'),device='cpu',tuning=None)
cfg.yaml_cfg['train_dataloader']['num_workers']=0
s=SimpleNamespace(model=cfg.model,ema=cfg.ema,optimizer=cfg.optimizer,criterion=cfg.criterion,device='cpu')
initial=initialize_fresh_solver(s,base/'ecdet_x_o3652coco.pth')
keys=set(s.model.state_dict())
attach(s,torch)
loader=cfg.train_dataloader
loader.set_epoch(0)
samples,targets=next(iter(loader))
# Cut the backward graph at the backbone in this bounded CPU check only.
s.model.train()
s.criterion.train()
s.model.backbone.requires_grad_(False)
p=s.model.dense_aux[-1].weight
q=next(v for k,v in s.model.named_parameters() if k.startswith('encoder.') and '.conv.weight' in k)
before=[v.detach().clone() for v in (p,q)]
pred=s.model(samples[:1],targets=targets[:1])
loss=s.criterion(pred,targets[:1],epoch=0,step=0,global_step=0,epoch_step=len(loader))
total=sum(loss.values())
assert torch.isfinite(total) and loss['loss_dense_aux']>0
total.backward()
norm=torch.nn.utils.clip_grad_norm_(s.model.parameters(),.1,error_if_nonfinite=True)
s.optimizer.step()
s.ema.update(s.model)
delta=[float((v.detach()-b).norm()) for v,b in zip((p,q),before)]
assert min(delta)>0 and s.ema.updates==1 and set(native_ema(s))==keys
assert not torch.cuda.is_initialized()
result=dict(scope='CPU FP32 batch1, backbone no grad, no scheduler',matcher=len(targets[0]['boxes']),
            total=float(total.detach()),aux=float(loss['loss_dense_aux'].detach()),preclip_norm=float(norm),
            l2_change_aux_encoder=delta,ema=s.ema.updates,native_keys=len(keys),train_n=len(loader.dataset),
            pretrained_nonhead=initial['parameter_coverage']['compatible_nonhead_parameter_coverage'],
            seconds=time.time()-start,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
print('PROBE_RESULT',json.dumps(result))
