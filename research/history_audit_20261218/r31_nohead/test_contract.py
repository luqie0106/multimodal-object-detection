"""Use the exact mature script's compose AST with a no-data tiny synthetic head."""
import ast
from dataclasses import replace
from pathlib import Path
import sys
from types import ModuleType

sys.path.insert(0,str(Path.cwd()))
import numpy as np
from e05_competition_eval import Box
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms
from research.r44_production.fusion import make_pool
from mechanism import compose_both

SRC=Path('runs/research/mature-replay-20261217a/joint/core.py')
def check():
    body=next(a for a in ast.parse(SRC.read_text()).body if isinstance(a,ast.FunctionDef) and a.name=='compose')
    core=ModuleType('synthetic_production')
    w=[Box(0,(.30,.30,.14,.15),.71),Box(0,(.301,.301,.14,.15),.65),Box(8,(.7,.4,.2,.2),.04)]
    plus_c=Box(1,(.5,.5,.12,.12),.90)
    plus_b=Box(2,(.8,.7,.1,.1),.99)
    count=[0]
    def real_fuse(pp,thr,ww):
        count[0]+=1
        assert thr==.75 and ww==[2.,2.,2.]
        return list(w)
    class Head:
        def predict(self,x):
            return np.asarray([.01,1,1,1,1])
    core.__dict__.update(dict(fuse=real_fuse, make_pool=make_pool, nms=nms, submit=submit,
        ww=np.array([2.,2.,2.]),c4={'im':[plus_c]},best={'im':[plus_b]},cfg={'best_weight':4},
        heads=[Head()],fold={'im':0},pool_features=lambda pool,*a:np.arange(len(pool)),
        ix={'R6':0,'R7':1},replace=replace,np=np))
    exec(compile(ast.Module(body=[body],type_ignores=[]),str(SRC),'exec'),core.__dict__)
    p=[[],[],[]]
    original=core.compose(p,'im','REF')['REF']
    count[0]=0
    ref,nohead,receipt=compose_both(core,p,'im')
    assert count==[1] and ref==original
    assert [b.xywh for b in ref if b.category==0]==[w[1].xywh]
    assert [b.xywh for b in nohead if b.category==0]==[w[0].xywh]
    assert [b.confidence for b in nohead if b.category==0]==[.71]
    assert {b.category for b in nohead}=={0,1,2,8}
    assert receipt['new_geometries']==receipt['lost_geometries']==1 and receipt['ref_c4']==receipt['nohead_c4']==1
    assert core.make_pool is make_pool
    print("PASS exact mature compose AST; 1 fusion; raw pre-credit score changes actual NMS winner, preserves both bypasses")
if __name__=='__main__':check()
