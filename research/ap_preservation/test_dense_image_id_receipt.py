"""CPU-only validation of the exact pure telemetry helper, never imports the trainer."""
import ast
from collections import Counter
import json
from pathlib import Path
import sys

import torch

assert torch.version.cuda is not None and not torch.cuda.is_initialized()
d=Path(sys.argv[1])
node=next(n for n in ast.parse(d.read_text()).body
          if isinstance(n,ast.FunctionDef) and n.name=='log_source_ids')
scope={}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(d),'exec'),scope)
log_source_ids=scope['log_source_ids']
torch.set_num_threads(1)

def target(ids):
    return {'image_id':torch.as_tensor(ids,dtype=torch.int64),'boxes':torch.zeros((2,4))}

# Same metadata contracts as native COCO and Mosaic create_mosaic_from_cache.
tile=[target([742]),target([31]),target([742]),target([90])]
mosaic=target(torch.cat([x['image_id'] for x in tile]))
native=target([19])
batch=[native,mosaic]
saved=[{k:x.clone() for k,x in t.items()} for t in batch]
result=log_source_ids(batch)
assert result==[[19],[742,31,742,90]]
assert log_source_ids([target(38),target([40])])==[[38],[40]]
assert log_source_ids([mosaic,native])==[[742,31,742,90],[19]]
assert all(torch.equal(saved[i][k],t[k]) for i,t in enumerate(batch) for k in t)
series=[result,log_source_ids([target([1]),target([7])])]
assert json.loads(json.dumps(series))==series
assert dict(Counter(len(t) for b in series for t in b))=={1:3,4:1}
# Native MixUp is disabled in both frozen YAMLs. If extra collateral metadata
# appears, record only the native image_id the collate provides, not fake donor IDs.
t={**native,'mixup':torch.tensor([.49,.51])}
assert log_source_ids([t])==[[19]]
for x in (torch.tensor([],dtype=torch.int64),torch.tensor([[13,14]]),torch.tensor([.5]),
          torch.tensor([True]),torch.tensor([-1])):
    try: log_source_ids([{'image_id':x}])
    except TypeError: pass
    else: raise AssertionError('invalid native identity unknowingly coerced')
assert not torch.cuda.is_initialized()
print('PASS: real CPU tensors; singleton/scalar, Mosaic ordered source IDs incl. duplicates, mixed batch/boundaries, no mutation, JSON/summary, no invented MixUp identity, invalid metadata rejected, no CUDA initialization')
