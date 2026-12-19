"""Bind the only authorized EDGE320 recovery to its true native + CPU closure."""
import fcntl,hashlib,json,os,subprocess,time
from pathlib import Path

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
U='clean1400-edge320-20261219a-r1'
D=ROOT/'runs/research'/U
OPS=Q/'e7-finish-approved-batch-20261219a'
HOLD='e7-approved-batch-hold-after-edge_resume-20261219a'
PLAN='aa37368f0f7b506219fc4eb12568eddeab27d31d7fe445f1ddd1ab453c334a90'
PRIOR='19e69198a4c727b26d5009107debe9d3d9bbd7b490e656fd938b8cf5aff31d0d'
AUTH='Sentinel_0f90d533010881919ef6a22248a4a131'

def req(x,m):
    if not x:raise RuntimeError(m)
def rd(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(name):
    q=subprocess.run(['systemctl','--user','show',name,'-p','ActiveState','-p','MainPID','-p','ControlPID','-p','ControlGroup'],timeout=3,check=False,capture_output=True,text=True)
    p=dict(x.split('=',1) for x in q.stdout.splitlines() if '=' in x)
    req(p.get('ActiveState') in ('inactive','failed') and p.get('MainPID')==p.get('ControlPID')=='0',
        'actual process still live or status unknown: '+name)
    if p.get('ControlGroup'):
        e=Path('/sys/fs/cgroup')/p['ControlGroup'].lstrip('/')/'cgroup.events'
        req(e.is_file() and 'populated 0' in e.read_text().splitlines(),'observed still populated '+name)
    return p
def save_new(p,doc):
    if p.exists():
        req(rd(p)==doc,'earlier immutable close receipt differs')
        return
    t=p.with_suffix('.pending')
    with t.open('x') as f:
        json.dump(doc,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(t,p);t.unlink()
    x=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(x)
    finally:os.close(x)

def main():
    state=Q/'state.json'
    guard=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
    with (Q/'control.lock').open('r+b') as ql,(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('r+b') as lock,(guard/'replay-heavy.lock').open('r+b') as replay:
        for f in (ql,lock,replay):
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=rd(state)
        req(q['paused'] and q['pause_policy']==dict(manual=True,system=None) and not q.get('release_fence')
            and not any(x['status']=='running' for x in q['tasks']),'run or unsafe resource fence still active')
        row,bar=q['tasks'][183:185]
        req(row['spec']['id']==U and bar['spec']['id']==HOLD and
            row['status'] in ('done','failed') and bar['status']=='done' and
            all(x['release_proof']['safe'] is True and not x['release_proof']['gpu']['compute_apps'] for x in (row,bar))
            and row['edge_resume_owner']==AUTH and row['previous_attempt_terminal_sha256']==PRIOR and
            (row['logical_slot'],row['attempt_ordinal'],bar['logical_slot'],bar['attempt_ordinal'])==(168,13,168,14),
            'wrong native edge resume or hold')
        h=Path(bar['spec']['terminal_receipt'])
        req(sha(h)==bar['formal_terminal']['sha256'] and rd(h)['plan_sha256']==PLAN and rd(h)['for_subject']==U,
            'native manual hold not reconciled')
        gp=D/'extract-terminal.json';g=rd(gp)
        req(row['formal_terminal']['kind']=='fresh' and row['formal_terminal']['sha256']==sha(gp) and
           g['verified_gpu_release'] and g['prior_attempt_sha256']==PRIOR and
           0<=g['gpu_lock_s']<=1200 and 8.045933<=g['cpu_s']<2100 and 29.0543286<=g['wall_s']<2400,
           'true edge immutable extraction/budget mismatched')
        gu=unit('mmd-'+U+'-gpu.service');cu=unit('mmd-'+U+'-score.service')
        sp=D/'score-terminal.json'
        if row['status']=='done':
            req(g['outcome']=='COMPLETE' and g['exit_code']==0 and sha(D/'feature.json')==g['feature_sha'],
                'false success, no separately sealed real feature')
            a=rd(sp)
            req(a['source']==g['source'] and a['feature_sha']==g['feature_sha'] and a['gpu_lock_s']==g['gpu_lock_s']
                and g['cpu_s']<=a['cpu_s']<=2100 and g['wall_s']<=a['wall_s']<=2400,'score not bound to exact sealed feature/source/cumulative budget')
            if a['outcome']=='COMPLETE' and a['exit_code']==0:
                result=D/'result.json'
                z=rd(result)
                req(sha(result)==a['result_sha'] and z['exit_code']==0 and set(z['scores'])=={'REF','EDGE','PERM'},
                    'false successful score')
                outcome='EDGE_R1_COMPLETE';result_sha=sha(result)
            else:
                req(a['outcome']=='ENGINEERING_STOP' and a['exit_code']!=0 and a['result_sha'] is None,
                    'score not terminal; no automatic next stage')
                outcome='EDGE_R1_SCORE_ENGINEERING_STOP';result_sha=None
            ssha=sha(sp);cpu=a['cpu_s'];wall=a['wall_s']
        else:
            req(g['outcome']=='ENGINEERING_STOP' and g['exit_code']!=0 and not sp.exists(),
                'cannot treat a partial or active CPU score as no-score engineering stop')
            outcome='EDGE_R1_EXTRACTION_ENGINEERING_STOP';result_sha=ssha=None;cpu=g['cpu_s'];wall=g['wall_s']
        drv=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=4).strip()
        req(not drv,'driver active')
        path=OPS/'edge-r1-actual-close.json'
        data=dict(outcome=outcome,source=g['source'],edge_task=184,hold_task=185,edge_rank=[168,13],
           permit_owner=AUTH,prior_terminal_sha256=PRIOR,extract_terminal_sha256=sha(gp),
           score_terminal_sha256=ssha,result_sha256=result_sha,hold_terminal_sha256=sha(h),
           cpu_s=cpu,wall_s=wall,gpu_lock_s=g['gpu_lock_s'],gpu_unit=gu,cpu_unit=cu,
           manual_hold=True,actual_gpu_and_replay_locks_free=True,compute_apps=[])
        save_new(path,data)
        print(json.dumps(dict(path=str(path),sha256=sha(path),**data)))
if __name__=='__main__':
    os.umask(0o077);main()
