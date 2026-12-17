#!/usr/bin/env python3
"""Read queue transport state separately from authoritative job outcome."""
import json
import sys
from pathlib import Path

RECEIPTS = {
    'mature-endpoints-stage2-20261217a': 'complete.json',
    'h4x-realhs-20261217a': 'complete.json',
}
ENGINEERING = {'ENGINEERING_STOP', 'ENGINEERING_FAILURE', 'FAILED', 'TIMEOUT', 'ERROR'}
NEGATIVE = {'SCIENTIFIC_STOP', 'RESEARCH_STOP', 'NO_GO', 'NEGATIVE', 'STOP'}
COMPLETE = {'COMPLETE', 'COMPLETED', 'SUCCESS', 'PASS', 'GO', 'ACCEPTED', 'PACKAGE_READY', 'READY'}
def classify(task, receipt):
    if task.get('status') in {'queued','running','cancelled','skipped'}:
        return task['status'].upper()
    if task.get('exit_code') not in (None,0) or task.get('status') in {'failed','interrupted'}:
        return 'ENGINEERING_FAILURE'
    if not isinstance(receipt,dict):
        return 'EXECUTION_DONE_UNVERIFIED'
    if receipt.get('exit_code') not in (None,0):
        return 'ENGINEERING_FAILURE'
    for key in ('outcome','result','scientific_verdict','verdict','status'):
        value=receipt.get(key)
        if not isinstance(value,str): continue
        value=value.strip().upper().replace('-','_').replace(' ','_')
        if value in ENGINEERING: return 'ENGINEERING_FAILURE'
    for key in ('scientific_verdict','verdict','outcome','result','status'):
        value=receipt.get(key)
        if not isinstance(value,str): continue
        value=value.strip().upper().replace('-','_').replace(' ','_')
        if value in NEGATIVE: return 'SCIENTIFIC_STOP'
        if value in COMPLETE: return 'COMPLETED'
    return 'EXECUTION_DONE_UNVERIFIED'

def annotate(q):
    for t in q.get('tasks',[]):
        spec=t.get('spec',{})
        name=spec.get('terminal_receipt') or RECEIPTS.get(spec.get('id'))
        r=None
        if name and t.get('status') in {'done','failed','interrupted'}:
            path=Path(name)
            if not path.is_absolute(): path=Path(spec['directory']).parent/path
            try:
                r=json.loads(path.read_text())
            except (OSError,ValueError):
                pass
            t['terminal_receipt_path']=str(path)
        t['task_outcome']=classify(t,r)
    return q

def test():
    t={'status':'done','exit_code':0}
    assert classify(t,{'outcome':'ENGINEERING_STOP'})=='ENGINEERING_FAILURE'
    assert classify(t,{'outcome':'COMPLETE','scientific_verdict':'STOP'})=='SCIENTIFIC_STOP'
    assert classify(t,{'result':'COMPLETE'})=='COMPLETED'
    assert classify(t,{'result':'unexpected'})=='EXECUTION_DONE_UNVERIFIED'
    assert classify(t,None)=='EXECUTION_DONE_UNVERIFIED'
    assert classify({'status':'running'}, {'result':'COMPLETE'})=='RUNNING'
    assert classify({'status':'failed','exit_code':1}, {'outcome':'COMPLETE'})=='ENGINEERING_FAILURE'

if __name__=='__main__':
    if sys.argv[1:]==['--test']: test()
    else: print(json.dumps(annotate(json.loads(Path(sys.argv[1]).read_text())),indent=2))
