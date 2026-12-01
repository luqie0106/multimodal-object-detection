"""CPU source-level probe of the published RT-DETRv4 gradient-name filter.

Executes the exact downloaded helper with scalar gradient stubs, not a detector.
The stub reproduces only the helper's detach/abs/sum/item contract.
"""
import ast
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/research/mmd-r30-astra/E07'
OUT.mkdir(exist_ok=False)
t=perf_counter()
base='https://raw.githubusercontent.com/AIMIA-PKU/RT-DETRv4/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/'
sources={}
for name in ('det_engine.py','det_solver.py'):
    url=base+'engine/solver/'+name
    with urlopen(Request(url,headers={'User-Agent':'MMD-R30-research/1.0'}),timeout=60) as r:
        data=r.read()
    (OUT/name).write_bytes(data)
    sources[name]={'url':url,'sha256':sha256(data).hexdigest(),'bytes':len(data)}
tree=ast.parse((OUT/'det_engine.py').read_text())
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_compute_encoder_transformer_grad_percentage')
namespace={'torch':SimpleNamespace(nn=SimpleNamespace(Module=object)),'math':math}
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(OUT/'det_engine.py'),'exec'),namespace)


class Gradient:
    def __init__(self,value): self.value=value
    def detach(self): return self
    def abs(self): return Gradient(abs(self.value))
    def sum(self): return self
    def item(self): return self.value


class ModelStub:
    def __init__(self,prefix): self.prefix=prefix
    def named_parameters(self):
        return [(self.prefix+'encoder.encoder.0.weight',SimpleNamespace(grad=Gradient(4.0))),
                (self.prefix+'backbone.weight',SimpleNamespace(grad=Gradient(6.0)))]


helper=namespace[fn.name]
unwrapped=helper(ModelStub('')); ddp=helper(ModelStub('module.'))
assert unwrapped==0 and ddp==40
result={'id':'R30-E07-RTv4-name-filter','utc':datetime.now(timezone.utc).isoformat(),
        'unwrapped_percent':unwrapped,'ddp_prefixed_percent':ddp,'expected_from_same_gradient_magnitudes':40,
        'sources':sources,'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'interpretation':'Exact helper matches only module.encoder.encoder prefix. Unwrapped model reports zero; solver resets adaptive weight to default. Not a full training/GPU experiment.',
        'seconds':perf_counter()-t,'exit_code':0}
(OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); (OUT/'exit_code.txt').write_text('0\n')
print(json.dumps(result,indent=2))
