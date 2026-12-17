"""Read-only canonical pilot status. Do not mistake transport done for scientific success."""
import json
from owl_pilot import (JOB,J,ORIG_QUEUE,MODEL_UNIT,TAIL_UNIT,unit,active,drained)
from phase_contract import projection,sha,TERMINAL
q=json.loads(ORIG_QUEUE.read_text())
matching=[t for t in q['tasks'] if t['spec']['id']==JOB.name]
assert len(matching)==1
t=matching[0]
s=J.read() if J.j.exists() else None
states={name:unit(name) for name in (MODEL_UNIT,TAIL_UNIT)}
out=projection(t['status'],s)
advice=None
if s and out in ('CPU_PENDING','CPU_RUNNING') and t['status']!='running' and drained(TAIL_UNIT,states[TAIL_UNIT]):
    out='UNRECONCILED_ENGINEERING_FAILURE'
    advice='terminal publisher missed after proven detached exit; only approved reconcile, do not rerun export or scoring'
elif s and out in TERMINAL and not (JOB/'complete.json').is_file():
    out='TERMINAL_RECEIPT_NEEDS_REPUBLICATION'
    advice='original terminal journal exists; reconcile republishes identical complete.json without compute'
print(json.dumps({'id':JOB.name,'legacy_transport':t['status'],'science':out,'advice':advice,
 'phase_receipt_sha':sha(J.j) if s else None,'cpu_handoff_active':active(states[TAIL_UNIT]),
 'formal_receipt':str(JOB/'complete.json') if (JOB/'complete.json').exists() else None,
 'units':states,'phase_history':s['events'] if s else [],'caps':J.caps,'resources':s['resources'] if s else None,
 'backlog_index':q['tasks'].index(t)+1},indent=2,allow_nan=False))
