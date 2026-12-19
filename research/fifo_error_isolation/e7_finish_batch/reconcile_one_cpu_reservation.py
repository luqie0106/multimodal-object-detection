"""Retire only the expired, demonstrably closed §1 score reservation."""
import argparse,copy,fcntl,hashlib,importlib.util,json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
G=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
D=ROOT/'runs/research/clean1400-crop-verifier-20261219a-async-v3'
U='mmd-clean1400-crop-verifier-20261219a-score-v3.service'
GUARD_SHA='c95954c3611b23fb9f26b8d647768995d4439d166f13e00a2e12af9470adaf23'
COMP='575683247ebc8c1909be18d52a7190cb391de4a901f5d2a364b69f7bb5627035'
RUN_INV='96b1b435d7964bf1926d8ad7cfe6e5f0'
REVIEWED_STATE='d4a73408f27ea4b6d725b6fc4a673c429a43e4ba8ecf0aed75a3c11f0e1c48b1'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def require(x,m):
    if not x:raise RuntimeError(m)
def save_new(p,d):
    with p.open('x') as f:
        os.fchmod(f.fileno(),0o600);json.dump(d,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
        f.flush();os.fsync(f.fileno())

def syncdir(p):
    d=os.open(p,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)

def loaded():
    f=G/'control.py';require(h(f)==GUARD_SHA,'shared guard changed')
    s=importlib.util.spec_from_file_location('verified_original_reserve_control',f)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def check(m,current,approval_now):
    q=rd(Q/'state.json')
    require(q['paused'] is True and q['pause_policy']==dict(manual=True,system=None) and not q.get('release_fence') and
        not any(x['status']=='running' for x in q['tasks']),'actual native FIFO not held or accounting unsafe')
    crop=q['tasks'][172];hold=q['tasks'][178];edge=q['tasks'][179]
    require((crop['spec']['id'],crop['status'],hold['status'],edge['status'])==
        ('clean1400-crop-verifier-20261219a','done','done','failed')
        and all(x['release_proof']['safe'] for x in (crop,hold,edge))
        and q['tasks'][181]['status']=='queued','wrong three-study chain')
    c=rd(D/'score-terminal.json');a=rd(D/'score-claimed.json');s=rd(D/'score-launch.json')
    require(h(D/'score-terminal.json')==COMP and c['outcome']=='COMPLETE' and c['exit_code']==0 and
        a['extraction_sha']==c['extraction_sha']==h(D/'complete.json') and s['unit']==U and a['reservation']['unit']==U
        and c['new_gpu_s']==0 and c['swap_peak']==0,'exact scorer/claim/feature release not proved')
    p=m.props(U);sample=m.cgroup(p)
    z=subprocess.run(['systemctl','--user','show',U,'-p','MainPID','-p','ControlPID','-p','ActiveState','-p','ControlGroup','-p','InvocationID'],
       check=False,capture_output=True,text=True,timeout=3)
    live=dict(t.split('=',1) for t in z.stdout.splitlines() if '=' in t)
    require(not m.live(sample) and (live['MainPID'],live['ControlPID'],live['ActiveState'],live['ControlGroup'])==('0','0','inactive',''),
       'old CPU service still has live owner/descendants')
    require(live['InvocationID'] in ('',RUN_INV),'unexpected score service invocation')
    r=current['units'][U]
    require((r['memory_ceiling'],r['swap_ceiling'],r['cpus'],r['priority'])==(5368709120,0,[6],4)
          and current['units'].keys()=={U} and h(G/'state.json')==REVIEWED_STATE
          and 0<=r['reserved_at']-a['reservation']['at']<=1
          and 0<=(D/'score-claimed.json').stat().st_mtime-r['reserved_at']<=1,
          'reservation does not bind exact independent snapshot / dispatch claim')
    now=time.time()
    require(r['reserved_at']+120<=now,'original 120-second removal window has not elapsed')
    return dict(target=U,now=now,reserved_at=r['reserved_at'],age_seconds=now-r['reserved_at'],
      original_window_s=120,original_guard_controls_sha256=GUARD_SHA,old_scorer_invocation=RUN_INV,
      actual_live_status=live,score_terminal_sha256=COMP,claim_sha256=h(D/'score-claimed.json'),
      old_extraction_sha256=c['extraction_sha'],owner_operation=approval_now,zero_gpu=True,
      resource_thresholds_unchanged=True,do_not_mask_other_reservations=True)

def main(mode):
    ops=Path(__file__).resolve().parent
    m=loaded();S=G/'state.json'
    with m.locked(),(G/'replay-heavy.lock').open('r+b') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        current=m.load()
        p=check(m,current,'STALE_COMPLETED_CROP_RESERVATION_ONLY')
        if mode=='preview':
            print(json.dumps(dict(outcome='READ_ONLY_EXPIRED_RESERVATION_PROVED',**p)));return
        before=ops/'crop-reservation-before.json'
        old_hash=h(S)
        save_new(before,current);syncdir(ops)
        clean=copy.deepcopy(current);del clean['units'][U]
        require(m.load()==current and h(S)==old_hash,'reservation changed since the exact comparison')
        # Same reserve.lock and same 120s/not-live rule as native reserve();
        # different only in that this retired record is not replaced by a dummy.
        tmp=S.with_name('.retire-expired-crop-score.pending')
        save_new(tmp,clean);os.chmod(tmp,S.stat().st_mode&0o777)
        os.replace(tmp,S);syncdir(G)
        require(m.load()==clean and {k:v for k,v in current['units'].items() if k!=U}==clean['units'],
                'unexpected guard state readback')
        save_new(ops/'crop-reservation-release.json',dict(outcome='ONE_EXPIRED_RESERVATION_RETIRED',before_sha256=old_hash,
              after_sha256=h(S),native_queue_never_modified=True,**p))
        syncdir(ops)
        print((ops/'crop-reservation-release.json').read_text())

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('mode',choices=('preview','retire-exact'));v=a.parse_args()
    os.umask(0o077);main(v.mode)
