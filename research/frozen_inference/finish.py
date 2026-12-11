"""Collect completed independent decisions; never relaunch an experiment."""
import json,sys,hashlib,datetime,subprocess
from pathlib import Path
R=Path('/home/luqie/projects/mmd');O=R/'runs/ops/frozen-inference-20261211'
pid=subprocess.check_output(['systemctl','--user','show','mmd-frozen-inference-C-scope-20261211','-p','MainPID','--value'],text=True).strip()
if pid.isdigit() and int(pid)>0:subprocess.run(['tail','--pid='+pid,'-f','/dev/null'],check=True)
def read(rel):
    p=O/rel
    return json.loads(p.read_text()) if p.exists() else None
r=dict(experiment='frozen-inference-20261211',finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),A_source_commit=(O/'A-source-commit.txt').read_text().strip(),BC_source_commit=(O/'BC-source-commit.txt').read_text().strip(),supplement_source_commit=(O/'supplement-source-commit.txt').read_text().strip(),tasks={})
for task,p in [('A','A/results.json'),('B','B-score/results.json'),('C','C-score-smallmedium/results.json')]:
    value=read(p);gpu=read(task+'-view/report.json') if task!='A' else None
    r['tasks'][task]=dict(status='complete' if value and value.get('exit_code')==0 else 'engineering-incomplete',decision=value.get('decision') if value else None,result_path=str(O/p),cpu_s=value.get('cpu_s') if value else None,wall_s=value.get('wall_s') if value else None,gpu=gpu)
r['A_geometry_supplement']=read('A-geometry/results.json');r['B_border_supplement']=read('B-border.json');r['C_coverage_supplement']=read('C-coverage.json')
r['C_scope_correction']=read('C-scope-correction.json')
r['C_primary_source_commit']=(O/'C-primary-source-commit.txt').read_text().strip()
r['BC_execution']=read('complete-BC.json')
r['GPU_total_wall_s']=sum((v['gpu'] or {}).get('wall_s',0) for v in r['tasks'].values())
r['GPU_total_forwards']=sum((v['gpu'] or {}).get('forwards',0) for v in r['tasks'].values())
r['A_total_cpu_s']=(r['tasks']['A']['cpu_s'] or 0)+(r['A_geometry_supplement'] or {}).get('cpu_s',0)
r['historical_decision']=json.loads((R/'runs/ops/flip-tta-20261211/h600/decision.json').read_text())['decision']
r['historical_decision_unchanged']=hashlib.sha256((R/'runs/ops/flip-tta-20261211/h600/decision.json').read_bytes()).hexdigest()=='181a027d1843b388cf3789cf47830f0782e93966a30cdc34ba9ee81655f2dac5'
r.update(test_reads=0,production=False,upload=False,training=False,exit_code=0 if all(v['status']=='complete' for v in r['tasks'].values()) else 1)
(O/'complete-primary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(r),flush=True)
raise SystemExit(r['exit_code'])
