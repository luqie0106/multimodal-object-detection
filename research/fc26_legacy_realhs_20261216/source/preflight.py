"""Synthetic production API admission; opens no actual candidates or images."""
import ast
import os
from pathlib import Path
from importlib.metadata import version
from collections import Counter
import tempfile

import numpy as np
from e05_competition_eval import Box, valid_box
from r9_cpu.util import iou_matrix
from sealed import ROOT,RUN,atomic,sha
from fusion import cap_geometry,trace,P,p

assert os.environ["CUDA_VISIBLE_DEVICES"]==""
assert all(version(k)==v for k,v in p["prodenv_versions"].items())
assert all(sha(ROOT/k)==v for k,v in p["source_pins"].items())
nodes=ast.parse((ROOT/"research/r44/run.py").read_text()).body
ref=next(node for node in nodes if isinstance(node,ast.FunctionDef) and node.name=="balanced_geometry")
ns=dict(np=np,Box=Box,iou_matrix=iou_matrix)
exec(compile(ast.Module(body=[ref],type_ignores=[]),"pinned R44 balanced_geometry","exec"),ns)

pools=[[] for _ in range(26)]
pools[0]=[Box(1,(.50,.52,.25,.3),.88)]
pools[2]=[Box(1,(.49,.525,.24,.3),.81)]
pools[16]=[Box(1,(.507,.506,.25,.30),.90)]
pools[22]=[Box(1,(.507,.506,.25,.30),.91),Box(2,(.64,.62,.2,.25),.91)]
w=[.5]*26
f,cl=trace(pools,w)
assert f==P.fuse_tau(pools,w,.001) and len(f)==len(cl)==2
groups=np.arange(26,dtype=np.int64)
for g in p["historical_repeated_groups"]:groups[g]=g[0]
j=next(i for i,b in enumerate(f) if b.category==1)
old=f[j];c=cl[j]
target=cap_geometry(old,c,groups)
expect=ns["balanced_geometry"]([old],[c],groups)[0][0]
assert target==expect and target.xywh!=old.xywh and target.confidence==old.confidence and valid_box(target)
assert all(cap_geometry(b,rows,np.arange(26)).confidence==b.confidence for b,rows in zip(f,cl))
assert cap_geometry(old,c,np.zeros(26,dtype=np.int64)) is old
assert cap_geometry(f[1-j],cl[1-j],groups) is f[1-j]
with tempfile.TemporaryDirectory(dir=RUN) as tmp:
    # Test the real serializer on the same numeric classes as use at full scale.
    fpath=Path(tmp)/"receipt.json"
    c=Counter(records=int(np.int64(1)))
    atomic(fpath,dict(counts={k:int(v) for k,v in c.items()},weights=[float(x) for x in w],groups=groups.tolist()))
    assert fpath.is_file()
atomic(RUN/"preflight.json",dict(exit_code=0,
       source_pins_verified=True,numpy=version("numpy"),ensemble_boxes=version("ensemble-boxes"),
       production_synthetic_exact=True,credible_cap_equals_frozen_r44=True,identity_noop_preserved=True,
       receipt_numeric_contract=True))
