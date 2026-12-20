"""Pure local fixtures. Never invokes a queue, model, H600, subprocess or GPU."""
from pathlib import Path
from copy import deepcopy
import ast
import contract as C

def fixture():
    r={"tasks":[{'spec':{'id':f'fixture{i}'}} for i in range(240)]}
    for pos,ident in C.PREDECESSORS:
        r['tasks'][pos-1]={'spec':{'id':ident,'gpu':True},'status':'failed','pid':None,'finished':5.,
          'release_proof': {'safe':True,'kernel_gpu_lock':{'safe':True,'kernel_reacquired_after_prior_handle_closed':True},
          'gpu':{'compute_apps':[]}}}
    r['tasks'][-1]={'spec':{'id':C.ID,'gpu':True},'status':'running'}
    return r
def check_bad(r,idx=-1):
    try:C.predecessor_receipts(r,r['tasks'][idx])
    except RuntimeError:return
    raise AssertionError('unproved ordering passed')
def test():
    for p in Path('.').glob('*.py'):ast.parse(p.read_text(),feature_version=(3,10))
    r=fixture();assert len(C.predecessor_receipts(r,r['tasks'][-1]))==2
    check_bad(r,237)
    for i in (237,238):
        for field,value in [('status','queued'),('pid',44),('release_proof',{}),('finished',None)]:
            z=deepcopy(r);z['tasks'][i][field]=value;check_bad(z)
        z=deepcopy(r);z['tasks'][i]['release_proof']['gpu']['compute_apps']=[123];check_bad(z)
    print('PASS: Python 3.10 parse, safe failed predecessor allowed with native release, incorrect order/queued/pid/unproved/driver-active rejected; COLD ONLY')
if __name__=='__main__':test()
