"""Same old/new production MEDOID code and NumPy, small fixture; no GPU/AP or dispatch."""
import ast
from pathlib import Path
import gzip
import json
from tempfile import TemporaryDirectory

import numpy as np
import fusion as F
from audit_io import write_audit, verify_restored_audit
from resume_json import prior_receipts, targeted_trace
from sealed import ROOT,R1,R1_PINS,check


def main():
    actual,_=prior_receipts()   # Hash pinned real traceback and old run envelope.
    assert actual['stages']['exact_lb_trace']['exit']==1
    old=R1/'source/fusion.py'
    check(old,'0e59db1b81925a5fc0684ea69633035bf3e474e776954b9901cc28ce932fc31b')
    parsed=ast.parse(old.read_text())
    fn=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='medoid')
    env=dict(F.__dict__)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(old),'exec'),env)
    base=F.Box(1,tuple(map(np.float64,(.32,.30,.20,.20))),.91)
    good=(.20,.20,.40,.40)
    cl=[np.array((1,1.,1,0,*good)),np.array((1,1.,1,12,.24,.20,.44,.40)),np.array((1,1.,1,26,*good))]
    a,broken,old_status=env['medoid'](base,cl)
    b,fixed,new_status=F.medoid(base,cl)
    assert old_status==new_status=='changed' and a==b
    assert isinstance(broken['agreement'][0],np.int64)
    assert fixed==broken and all(type(x) is int for x in fixed['agreement'])
    try:json.dumps(broken)
    except TypeError as e:assert str(e)=='Object of type int64 is not JSON serializable'
    else:raise AssertionError('did not replicate actual failure type through the original MEDOID code')
    with TemporaryDirectory() as directory:
        out=Path(directory)/'audit.json.gz'
        try:write_audit(out,broken)
        except TypeError:pass
        else:raise AssertionError('broken row unexpectedly succeeded')
        assert not out.exists() and not any(Path(directory).iterdir())
        test=dict(first=[dict(seat=4,**fixed)])
        write_audit(out,test)
        with gzip.open(out,'rt') as f:assert json.load(f)==test
        assert verify_restored_audit(out,['first','other'],want_images=1,want_rows=1)==1
        for small in ('row','image'):
            try:verify_restored_audit(out,['first'],want_images=1+(small=='image'),want_rows=1+(small=='row'))
            except ValueError:pass
            else:raise AssertionError('complete gzip with missing rows was wrongly admitted')

    # Actual production source assembly + same per-class WBF trace. This uses
    # only synthetic rows; terminal admission tests the first actual production
    # interrupted prefix and exact on-disk coordinates from the sealed run.
    slots=[[] for _ in range(20)]
    slots[0]=[F.Box(1,(.15,.25,.20,.20),.95),F.Box(2,(.85,.55,.10,.10),.70)]
    slots[12]=[F.Box(1,(.16,.25,.20,.20),.80)]
    native={n:{'fixture':[]} for n in ('C3','Best','C4')}
    adds=[('r1',4),('r2',4),('irx',2),('L',2),('B',2)]
    oldw=[1.]*20;oldw[0]=5.5
    case=dict(additions=dict(C3=4,Best=4,C4=4),c4_nms=.7,best_weight=4,method='TransferExpanded')
    # Full composition for this fixture: 24.5+12+14=50.5 exactly.
    F.P._S.update(prepared={'fixture':slots},ww=oldw,native=native,
                   r45={n:{'fixture':[]} for n,_ in adds},jobs={F.ARM:(case,adds,.001,None)})
    per=slots+[[] for _ in range(8)]
    all_out,all_cl=F.trace(per,oldw+[4,4,4]+[x[1] for x in adds],.001)
    got,clusters=targeted_trace(F,'fixture',{1})
    i=[j for j,v in enumerate(all_out) if v.category==1]
    assert got==[all_out[j] for j in i] and len(clusters)==len(i) and i
    assert all(len(c)==len(all_cl[j]) and all(np.array_equal(x,y) for x,y in zip(c,all_cl[j]))
               for j,c in zip(i,clusters))
    print('PASS: real old failure receipt pinned, exact old MEDOID NumPy int64 failure reproduced, fixed atomic gzip, real source assembly class subset equivalent')


if __name__=='__main__':main()
