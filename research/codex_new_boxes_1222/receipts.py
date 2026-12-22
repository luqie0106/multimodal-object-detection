"""Summarize our TX service events without publishing raw logs or native banks."""
import json, os, re, subprocess, hashlib
from pathlib import Path
from datetime import datetime, timezone

D=Path(__file__).resolve().parents[1]
source=subprocess.check_output(['findmnt','-T',str(D),'-no','SOURCE'],text=True).strip()
assert source=='/dev/nvme0n1p3[/MMD-Astra-Q-20261221]'
raw=subprocess.check_output(['journalctl','--user','--since','2026-12-22 11:54','-u',
                             'codex-box-*','--until','2026-12-22 12:46','--no-pager','-o','json'],text=True)
units={}
for row in raw.splitlines():
    event=json.loads(row)
    text=event.get('MESSAGE','')
    name=re.search(r'codex-box-([a-z0-9-]+)\.service',text)
    if not name:
        continue
    key=name[1]
    z=units.setdefault(key,{})
    t=datetime.fromtimestamp(int(event['__REALTIME_TIMESTAMP'])/1e6,timezone.utc).isoformat()
    if text.startswith('Started '):
        z['started_utc']=t
    if 'status=' in text:
        z['exit_status']=text.split('status=')[-1]
    if 'Consumed ' in text:
        z['end_utc']=t
        z['usage']=text.split('Consumed ')[1]
for k,z in units.items():
    lines=(D/(k+'.log')).read_text(errors='replace').splitlines()
    z['terminal']=lines[-1][:80] if lines[-1].startswith(('COMPLETE','RuntimeError','Traceback')) else (
        'COMPLETE' if lines[-1].endswith('COMPLETE') else 'see stage receipt')
    if k.startswith('enc'):
        z['last_snapshot']=json.loads(lines[-2])
        z['processed']=int(lines[-1].split()[1])
assert sum(z.get('processed',0) for z in units.values())==2000
assert {k:v['exit_status'] for k,v in units.items() if 'exit_status' in v}=={
    'v-review':'1/FAILURE', 'region-pool':'1/FAILURE', 'region-pool-r1':'2/INVALIDARGUMENT'}
p=D/'region-pool-r1.log'
lines=p.read_text(errors='strict').splitlines()
scorelines=[i for i,m in enumerate(lines) if m.startswith('E05 ')]
done=next(i for i,m in enumerate(lines) if m.startswith('complete '))
audit=next(i for i,m in enumerate(lines) if m.startswith('AUDIT_PASS regions True '))
assert len(scorelines)==15 and max(scorelines)<done<audit<len(lines)-1
assert 'line 48: syntax error near unexpected token' in lines[-1]
units['region-pool-r1'].update(scored_cells=15,audit_output=True,terminal='outer shell parse error after score and audit',
                               observed_error=lines[-1].split('src/run.sh: ')[-1],
                               log_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
result=dict(units=units,source=source,folder=str(D),bytes=int(subprocess.check_output(
    ['du','-sb',str(D)],text=True).split()[0]),worker_settings=dict(nice=19,io='idle',cpu_quota='100%',
    cuda_visible_devices=''),notes='Exit codes transcribed only if systemd logged a status. Successful stages also have output receipts.')
with (D/'out/execution.json').open('x') as f:
    json.dump(result,f,allow_nan=False,indent=2)
print('recorded',len(units))
