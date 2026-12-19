"""One scoped #169 resource reconciliation: only the existing #176 no-GPU hold can run."""
import argparse,copy,fcntl,hashlib,importlib.util,json,os,re,subprocess,sys
from pathlib import Path

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
OPS=Q/'e7-priority-production-20261219a'
D=ROOT/'runs/production/r16-lb-realhs-20261218a'
NAMES=('r16-lb-realhs-20261218a','e7-priority-production-manual-hold-20261219a')
WHY='RESOURCE_RELEASE_UNVERIFIED:'+NAMES[0]
NEWEST='Sentinel_e8b384bb92088191ad8c5602f05aa488'
PLAN='a1ce71d61c5a4f57b98289ba486e64cdd10c7ee1109c0dd46109002f748499e7'
PSHA='6a39622c22fc6a36d8a6b38074520de74c089b5ab0cac1a4070138d70d41574a'
NATIVE={'queue.py':'51cf28acbe48942329974f8a24f0ea7d54fefb5f5efbf426831c1922a3609419',
   'outcome.py':'9ba373dfb65d2ac6d957011bfb3be81c4e6355a516b0e10dc3843c4fab9a0b15',
   'release.py':'d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799'}
COMPLETE='d9a6ff24e93fdfe0c7a957346725c7c0100d96359c5e524637e99d1b6667d54d'
SERVICE='8d8d1c2a15d7151a1a40318605d69a5ddc54de91ace024ba22deaae78aac2d49'
ZIP='fb537cb2aec1932ed7bde5381bd713b67261446d199b40caa123849605a1cfe4'
MONITOR='45a412088b3c3cf3e76d9d9f9039a69d80661dbece7a0cdbb12bb6bfb86990aa'
INV='d571ea95bb2243f1b65aa18967200a51'
KEY='e7_r16_monitor_release_reconciliation_v1'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def check(p,h):
    if not p.is_file() or p.is_symlink() or sha(p)!=h:raise RuntimeError('immutable pin mismatch '+str(p))
    return p
def require(b,s):
    if not b:raise RuntimeError(s)
def call(*v):return subprocess.run(v,check=True,capture_output=True,text=True,timeout=5).stdout.strip()
def dead(unit,invocation=None):
    z=dict(x.split('=',1) for x in call('systemctl','--user','show',unit,'-p','ActiveState','-p','MainPID','-p','ControlPID','-p','ControlGroup','-p','InvocationID').splitlines())
    require(z['ActiveState']=='inactive' and z['MainPID']==z['ControlPID']=='0' and not z['ControlGroup'],'unit still active '+unit)
    if invocation is not None:require(z['InvocationID']==invocation,'wrong collector invocation')
    return z

def safe_proof(s,m):
    r=s['tasks'][168];hold=s['tasks'][175]
    require(s['paused'] is True and s['pause_policy']==dict(manual=False,system=WHY) and not s.get('release_fence')
            and KEY not in s and not any(x['status']=='running' for x in s['tasks']), 'not the exact reconciled system pause')
    require(len(s['tasks'])==176 and (r['spec']['id'],hold['spec']['id'])==NAMES, 'unexpected native physical lineage')
    require((r['status'],r['task_outcome'],r['exit_code'])==('interrupted','RESOURCE_RELEASE_UNVERIFIED',0)
            and r['formal_terminal']['kind']=='fresh' and r['formal_terminal']['sha256']==COMPLETE,
            'wrong historical R16 terminal; never promote native state')
    prev=r['release_proof'];d=prev['new_or_changed_populated_services']
    require(prev['safe'] is False and set(d)=={'tx-monitor.service'} and d['tx-monitor.service'][0]==INV
            and not prev['gpu']['compute_apps'], 'unrecognized release delta')
    recovery=s['last_recovered_release']
    require(recovery['safe'] is True and not recovery['new_or_changed_populated_services'] and
            not recovery['gpu']['compute_apps'] and recovery['gpu']==prev['gpu'],'native recovery proof not clean')
    require((hold['logical_slot'],hold['attempt_ordinal'])==(168,4) and hold['stage']==0 and hold['status']=='queued'
           and hold['spec']['gpu'] is False and hold['e7_owner_plan']==PLAN,
           'wrong pending administrative row')
    require(s['owner_e7_priority_production_v1']['plan_sha256']==PLAN,'wrong previously approved prefix')
    for ix in (169,172,174):require(s['tasks'][ix]['status']=='queued','another task changed while waiting')
    n=copy.deepcopy(s)
    n['pause_policy']=dict(manual=False,system=None);m.sync_pause(n)
    a,_=m.eligible(n)
    require(a is not None and a['spec']==hold['spec'],'reconciliation would release unexpected task')
    return r,hold,n

def real_pins(r,hold,m):
    check(OPS/'plan.json',PLAN);p=check(OPS/'checked/e7_production.py',PSHA)
    q=hold['spec'];f=Path(q['directory'])/'pause.request'
    require(q['stages'][0]['argv']==['/usr/bin/python3','-Bu',str(p),'hold',str(OPS/'plan.json'),PLAN]
            and f.is_file() and not f.is_symlink() and sorted(x.name for x in f.parent.iterdir())==['pause.request']
            and not Path(q['terminal_receipt']).exists(),'administrative marker must be exact and fresh')
    co=rd(check(D/'complete.json',COMPLETE));service=rd(check(D/'service.json',SERVICE))
    require(Path(r['formal_terminal']['path'])==D/'complete.json' and
            (co['outcome'],co['exit_code'],co['accounting_complete'])==('COMPLETE',0,True)
            and (service['outcome'],service['service_exit'],service['complete_sha'])==('COMPLETE',0,COMPLETE)
            and co['package']['crc_pass'] is True and co['package']['images']==1000
            and co['package']['zip_sha256']==ZIP and co['package']['submitted'] is False,'R16 sealed result mismatch')
    check(D/'delivery/results.zip',ZIP)
    check(ROOT/'tools/tx_monitor/linux.py',MONITOR)
    active=dead('mmd-r16-lb-realhs-20261218a.service')
    mon=dead('tx-monitor.service',INV)
    branch=m.release.gpu_snapshot()
    require(branch==r['release_proof']['gpu'],'actual driver device/VRAM/app evidence changed')
    return dict(collector=mon,r16_unit=active,gpu=branch,native_guards_unchanged=True,source_terminal_sha256=COMPLETE,
        package_sha256=ZIP,historical_row_status_never_rewritten=True)

def main(mode,approval):
    if approval!=NEWEST:raise PermissionError('exact current owner-approved batch only')
    ops=Path(__file__).resolve().parent
    native=Q/'deploy-fault-isolation-20261219'
    for k,v in NATIVE.items():check(native/k,v)
    sys.path.insert(0,str(native));import queue as m
    assert Path(m.__file__)==native/'queue.py'
    file=Q/'state.json'
    with (Q/'control.lock').open('r+b') as sd,(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('r+b') as gpu:
        fcntl.flock(sd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=rd(file);r,h,new=safe_proof(old,m);proof=real_pins(r,h,m)
        if mode=='preview':
            print(json.dumps(dict(outcome='READ_ONLY_EXACT_ADMIN_HOLD_IS_NEXT',next=h['spec']['id'],proof=proof)));return
        backup=ops/'r16-reconcile-before.json';receipt=ops/'r16-release-proof.json'
        for p,v in ((backup,old),(receipt,proof|dict(owner=approval,next=h['spec']['id']))):
            require(not p.exists(),'prior reconciliation already attempted')
            with p.open('x') as f:
                os.fchmod(f.fileno(),0o600);json.dump(v,f,allow_nan=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        df=os.open(ops,os.O_DIRECTORY)
        try:os.fsync(df)
        finally:os.close(df)
        new[KEY]=dict(owner=approval,proof_sha256=sha(receipt),next=h['spec']['id'],previous_r16_terminal=COMPLETE)
        m.write(file,new)
        require(rd(file)==new and new['tasks']==old['tasks'],'unexpected queue write')
        print(json.dumps(dict(outcome='ONLY_EXISTING_NO_GPU_ADMIN_HOLD_RELEASED',next=h['spec']['id'],proof_sha256=sha(receipt))))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('preview','release-hold-only'));p.add_argument('owner_approval')
    a=p.parse_args();os.umask(0o077);main(a.mode,a.owner_approval)
