"""Read-only canonical pilot status. Transport done is not science success."""
import json
from owl_pilot import (APPROVAL,FROZEN,JOB,J,ORIG_QUEUE,MODEL_UNIT,TAIL_UNIT,unit,is_active,drained)
from phase_contract import projection,sha,TERMINAL

def project(transport,s,phase_sha,formal,readable,tail_exited):
    out=projection(transport,s)
    if readable:
        # Compare against the exact terminal journaling witness, not just the file's existence.
        good=(s is not None and out in TERMINAL and phase_sha is not None and isinstance(formal,dict)
              and formal.get('phase_sha')==phase_sha and formal.get('phase_outcome')==out
              and formal.get('outcome')==('ENGINEERING_STOP' if out=='FAILED' else out)
              and formal.get('manifest_sha')==FROZEN and formal.get('approval')==APPROVAL
              and formal.get('assets')==s.get('assets'))
        if not good:
            return 'UNVERIFIED_RECEIPT_CONFLICT','complete.json conflicts with the exact phase journal; preserve it, never report success or rerun',False
        return out,None,True
    if s and out in ('CPU_PENDING','CPU_RUNNING') and transport!='running' and tail_exited:
        return 'UNRECONCILED_ENGINEERING_FAILURE','terminal publisher missed after proven detached exit; only approved reconcile, do not rerun export or scoring',False
    if s and out in TERMINAL:
        return 'TERMINAL_RECEIPT_NEEDS_REPUBLICATION','original terminal journal exists; reconcile republishes identical complete.json without compute',False
    return out,None,False

def collect():
    q=json.loads(ORIG_QUEUE.read_text())
    matching=[t for t in q['tasks'] if t['spec']['id']==JOB.name]
    if len(matching)!=1: raise ValueError('expected exactly one OWL task')
    t=matching[0]
    s=J.read() if J.j.exists() else None
    phase_sha=sha(J.j) if s else None
    states={name:unit(name) for name in (MODEL_UNIT,TAIL_UNIT)}
    receipt=JOB/'complete.json'
    # A legacy unmodified run's complete.json is not a handoff pilot attestation.
    readable=receipt.exists() if s is not None else False
    formal=None
    if readable:
        try: formal=json.loads(receipt.read_text())
        except (OSError,ValueError): pass
    exited=bool(s and s['status'] in ('CPU_PENDING','CPU_RUNNING') and t['status']!='running'
                and drained(TAIL_UNIT,states[TAIL_UNIT]))
    out,advice,verified=project(t['status'],s,phase_sha,formal,readable,exited)
    return {'id':JOB.name,'legacy_transport':t['status'],'science':out,'advice':advice,
            'phase_receipt_sha':phase_sha,'cpu_handoff_active':is_active(states[TAIL_UNIT]),
            'formal_receipt':str(receipt) if readable else None,'formal_receipt_verified':verified,
            'units':states,'phase_history':s['events'] if s else [],'caps':J.caps,'resources':s['resources'] if s else None,
            'backlog_index':q['tasks'].index(t)+1}

if __name__=='__main__':
    print(json.dumps(collect(),indent=2,allow_nan=False))
