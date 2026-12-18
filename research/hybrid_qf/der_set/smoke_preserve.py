"""Synthetic unit contract only, with a genuine backward and both routes enabled."""
import json
import time
import torch

from native_compete import PreserveSet, assist, objective, quality_targets, select
from setfusion import corners

torch.set_num_threads(1)
torch.manual_seed(49218)
t=time.monotonic()

# Exactly represented native geometry in float64 on intake; replacing it
# with the FP32 continuous branch would change bits. Three detector families.
gt=torch.tensor([[.3137,.3309,.197,.191],[.5543,.3951,.215,.17]])
native=torch.tensor([[
    [.31370000031,.33090000019,.19700000031,.19100000019], [.4917,.386,.224,.186],
    [.335,.320,.189,.179], [.505,.416,.190,.175],
    [.287,.345,.218,.182], [.509,.372,.187,.180],
    [0,0,0,0],
]],dtype=torch.float64)
scores=torch.tensor([[.91,.69,.81,.65,.77,.60,0.]])
category=torch.tensor([[2,7,2,7,2,7,0]])
source=torch.tensor([[0,0,1,1,2,2,0]])
vectors=torch.randn(1,7,256)
valid=torch.tensor([[True]*6+[False]])
args=(native,scores,category,source,vectors,valid,valid.clone())
model=PreserveSet()
optim=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4)
out=model(*args)
y=objective(out,[(gt,torch.tensor([2,7]))],keep_detail=True)
assert y['matches']==2 and y['known_links']>y['positive_links']>0
assert len(set(y["details"][0]["seeds"]))==len(set(y["details"][0]["gt"]))==2
assert y['owners'][0,0].item()==0 and y['targets'][0,0,0,-1].item()==1
assert y['targets'][0,1,0,-1].item()==0
assert torch.equal(quality_targets(torch.tensor([.75,.95]))[:,0],torch.tensor([.5,1.]))
assert (out['quality'].diff(dim=-1)<=0).all()
assert torch.equal(out['native'].view(torch.int64),native.view(torch.int64))
optim.zero_grad()
y['loss'].backward()
params=dict(model.named_parameters())
names=['projections.0.weight','projections.1.weight','projections.2.weight','link.0.weight',
       'raw_quality.weight','generated_quality.weight','klass.weight','delta.weight']
grads={k:float(params[k].grad.norm()) for k in names}
assert all(x>0 for x in grads.values())
before={k:params[k].detach().clone() for k in names}
optim.step()
assert all(not torch.equal(before[k],params[k]) for k in names)
with torch.no_grad():
    real_by_step=[select(model(*args),0)['audit']['selected']]

# Fit the same tiny synthetic fixture to show exposure under the actual gate;
# not a data experiment, not improved scores as a scientific claim.
extra=24
for i in range(extra):
    z=model(*args);eff=objective(z,[(gt,torch.tensor([2,7]))])
    optim.zero_grad();eff['loss'].backward();optim.step()
actual=model(*args)
natural=select(actual,0)
assert (corners(natural['rows'][:,1:5])>=-1e-7).all() and (corners(natural['rows'][:,1:5])<=1+1e-7).all()
assert torch.equal(actual["native"].view(torch.int64),native.view(torch.int64))
assert torch.isfinite(objective(actual,[(gt[:0],torch.tensor([],dtype=torch.long))])['loss'])
real_by_step.append(natural['audit']['selected'])

# Separate controlled selector witness: native seed 0 and corrected seed 1,
# both pass the SAME real class+ordinal quality gate, then share set dedup.
# Fixed synthetic scores prove reachability; not evidence of natural ranking.
w={k:v.detach().clone() for k,v in actual.items()}
w['cls'].fill_(-5)
w['cls'][...,12]=9
w['cls'][0,0,2]=12
w['cls'][0,1,7]=12
w['quality'].fill_(.05)
w['quality'][0,0,0]=torch.tensor([.99,.97,.91,.87,.82])
w['quality'][0,1,1]=torch.tensor([.98,.94,.91,.82,.74])
p=select(w,0)
assert p['audit']['selected']==[1,1] and p['audit']['duplicates']['same_seed']==2
raw=p['rows'][p['kind']==0][0,1:5]
gen=p['rows'][p['kind']==1][0,1:5]
assert torch.equal(raw.view(torch.int64),native[0,0].view(torch.int64))
assert torch.equal(gen,w['generated'][0,1].to(native.dtype))
assert not ((gen==native[0,valid[0]]).all(-1)).any()
orig=torch.cat((category[0,0:1].to(native.dtype),native[0,0],scores[0,0:1].to(native.dtype)))[None]
off=assist(orig,p,enabled=False)
on=assist(orig,p,enabled=True)
assert torch.equal(off['rows'].view(torch.int64),orig.view(torch.int64))
assert torch.equal(on['rows'][0].view(torch.int64),orig[0].view(torch.int64))
assert on['added']==[0,1] and on['displaced']==0 and on['duplicates']==1
try:
    assist(orig.float(),p)
except ValueError:
    pass
else:
    raise AssertionError('mixed float32 REF would silently downcast exact native boxes')
assert torch.equal(orig.float(),assist(orig.float(),p,enabled=False)['rows'])

# At actual 100-output capacity, learned rows compete only for tail seats;
# a legitimate correction can displace a weak incumbent and duplicate rows
# do not cause a blanket drop of original native entries.
tail=orig.repeat(100,1)
tail[92:,0]=11
tail[92:,-1]=.001
filled=assist(tail,p,enabled=True)
assert torch.equal(filled['rows'][:92].view(torch.int64),tail[:92].view(torch.int64))
assert filled['added']==[0,1] and filled['displaced']==1 and len(filled['rows'])==100
print(json.dumps(dict(mode='synthetic CPU only',params=sum(v.numel() for v in params.values()),
     matched=y['matches'],known_links=y['known_links'],positive_links=y['positive_links'],
     matching_hypothesis=y['matching_hypothesis'],grads=grads,first_loss=float(y['loss']),
     synthetic_fit_steps=extra+1,natural_selection=real_by_step,
     natural_last_audit=natural['audit'],active_selector_witness=p['audit'],
     raw_bounds_bitwise=True,native_bypass_bitwise=True,generated_is_new=True,
     protected_witness={k:v for k,v in filled.items() if k!='rows'},
     seconds=time.monotonic()-t,torch=torch.__version__),
     indent=2,allow_nan=False))
