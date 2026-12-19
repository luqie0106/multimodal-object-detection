#!/usr/bin/env python3
"""Read-only status. Legacy .result/wrapper status cannot certify dependencies."""
import sys,json
from pathlib import Path
from outcome import terminal_path, assess

def decorate(q):
    for t in q.get('tasks',[]):
        if t.get('task_outcome'):continue
        mode=t.get('status')
        if mode in ('queued','running','cancelled','skipped','interrupted','failed','blocked'):
            t['display_outcome']=mode.upper()
        elif mode=='done':
            p=terminal_path(t['spec'])
            if p:
                try:r=json.loads(p.read_bytes()) if p.stat().st_size<8<<20 else None
                except (OSError,ValueError):r=None
                t['display_outcome']='LEGACY_'+assess(r,t.get('exit_code',0))
            else:t['display_outcome']='LEGACY_UNVERIFIED'
            t['dependency_grade']=False
    q['effective_order']=[{'position':n,'id':t['spec']['id'],'status':t['status']} for _,n,t in sorted(
        (((t.get('logical_slot',i),t.get('attempt_ordinal',0)),
          f"{t['logical_slot']}-R{t['attempt_ordinal']}" if 'recovery_of' in t else str(i),t)
         for i,t in enumerate(q.get('tasks',[]),1)),key=lambda a:a[0])]
    return q
if __name__=='__main__':print(json.dumps(decorate(json.loads(Path(sys.argv[1]).read_bytes())),indent=2))
