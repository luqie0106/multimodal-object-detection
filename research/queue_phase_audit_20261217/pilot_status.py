"""Read-only canonical pilot projection. Does not use transport done as research success."""
import json
from pathlib import Path
from phase_contract import projection,sha
from owl_pilot import JOB,J,ORIG_QUEUE,MODEL_UNIT,BOOT_UNIT,TAIL_UNIT,unit,active
q=json.loads(ORIG_QUEUE.read_text())
matching=[t for t in q['tasks'] if t['spec']['id']==JOB.name]
assert len(matching)==1
t=matching[0]
s=J.read() if J.j.exists() else None
states={name:unit(name) for name in (MODEL_UNIT,BOOT_UNIT,TAIL_UNIT)}
print(json.dumps({'id':JOB.name,'legacy_transport':t['status'],'science':projection(t['status'],s),
 'phase_receipt_sha':sha(J.j) if s else None,'cpu_handoff_held_by':BOOT_UNIT if active(states[BOOT_UNIT]) else None,
 'formal_receipt':str(JOB/'complete.json') if (JOB/'complete.json').exists() else None,
 'units':states,'phase_history':s['events'] if s else [],'caps':J.caps,'resources':s['resources'] if s else None,
 'backlog_index':q['tasks'].index(t)+1},indent=2,allow_nan=False))
