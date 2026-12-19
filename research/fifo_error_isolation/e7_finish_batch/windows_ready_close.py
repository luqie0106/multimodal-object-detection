"""Final read-only Linux handoff proof; does not switch OS or start work."""
import fcntl,hashlib,json,os,subprocess
from pathlib import Path

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
OPS=Q/'e7-finish-approved-batch-20261219a'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
L_STOP=Q/'l-e7-boundary-stop-20261219a'
B_FIT=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a/fit'
B_PROOF=ROOT/'runs/research/astra-codetr-swinb-b10-gpu-double-restore-20261218a-v4/complete.json'
MED='p2-medoid-lb-realhs-20261218a-after-sam-cap-recovery-after-edge'
C4='c4-e25-e50-history-20261218a'

def req(p,msg):
    if not p:raise RuntimeError(msg)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def j(p):return json.loads(p.read_bytes())
def call(*a):return subprocess.check_output(a,text=True,timeout=4)
def drained(u):
    x=dict(l.split('=',1) for l in call('systemctl','--user','show',u,'-p','MainPID','-p','ControlPID','-p','ActiveState','-p','ControlGroup').splitlines())
    req(x['ActiveState'] in ('inactive','failed') and x['MainPID']==x['ControlPID']=='0','active or unverified: '+u)
    if x['ControlGroup']:
        f=Path('/sys/fs/cgroup')/x['ControlGroup'].lstrip('/')/'cgroup.events'
        req(f.is_file() and 'populated 0' in f.read_text().splitlines(),'still populated: '+u)
    return x
def readback_checkpoint(path,sha,bytes_,inode):
    x=path.stat(follow_symlinks=False)
    req(x.st_size==bytes_ and x.st_ino==inode,str(path)+' no longer agrees with prior verified checkpoint inode')
    return dict(path=str(path),sha256_previously_verified=sha,bytes=x.st_size,inode=x.st_ino)

def main():
    with (Q/'control.lock').open('r+b') as ql,(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('r+b') as gpu,(GUARD/'replay-heavy.lock').open('r+b') as cpu:
        for lock in (ql,gpu,cpu):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=j(Q/'state.json')
        find=lambda i:[r for r in q['tasks'] if r['spec']['id']==i][0]
        req(q['paused'] is True and q['pause_policy']==dict(manual=True,system=None)
            and not q.get('release_fence') and not any(r['status']=='running' for r in q['tasks']),
            'true native manual-only hold or device release not observed')
        hist=q['owner_e7_finish_approved_batch_v1']
        req([x['role'] for x in hist[-3:]]==['EDGE_RESUME','MEDOID_CAP','C4'],
            'fixed tail dispositions incomplete; cannot imply completion')
        for k in hist[-3:]:
            s,b=map(find,(k['subject'],k['barrier']))
            req(s['status'] in ('done','failed') and b['status']=='done'
               and all(r['release_proof']['safe'] for r in (s,b)),'unsafe or incomplete named tail')
        b0=find('astra-codetr-b50-e20-rolling-20261219a')
        l0=find('astra-codino-l-e24-continue-20261218a-order-r1')
        req(b0['status']=='queued' and 'started' not in b0 and l0['task_outcome']=='INTERRUPTED_BY_PAUSE' and l0['release_proof']['safe'],
            'unexpected long-train lifecycle')
        edge=OPS/'edge-r1-actual-close.json'
        req(h(edge)=='0c092338729cdd27e323a0faaddd9486d79479f7a2d78c7a9769d95eacd52c99','not the independently closed edge')
        med=ROOT/'runs/production'/MED/'complete.json'
        r=ROOT/'runs/research'/C4
        cg=r/'complete.json';cs=r.with_name(C4+'-score-v2')/'score-terminal.json'
        native_q=find(C4); med_q=find(MED)
        req(h(med)==med_q['formal_terminal']['sha256'] and h(cg)==native_q['formal_terminal']['sha256'],'attempt receipt mismatch')
        scoring=None
        if j(cg)['outcome']=='SEALED_C4_TWO':
            scoring=j(cs)
            req(scoring['outcome'] in ('COMPLETE','STOP') and (scoring['outcome']!='COMPLETE' or
                (scoring['child_exit']==0 and scoring['score_sha']==h(cs.with_name('score-result.json')))),
                'true C4 CPU terminal not ready or complete score SHA not matched')
        services={
            u:drained(u) for u in (
             'mmd-clean1400-crop-verifier-20261219a-score-v3.service',
             'mmd-clean1400-image-presence-20261219a-score.service',
             'mmd-clean1400-edge320-20261219a-r1-score.service',
             'mmd-clean1400-edge320-20261219a-r1-gpu.service',
             'mmd-r16-lb-realhs-20261218a.service',
             'mmd-astra-codino-l-e24-continue-20261218a-order-r1-e10-a0-607324d6c4a5.service',
             'mmd-astra-codetr-b50-e20-fit.service',
             'mmd-'+MED+'.service',
             'mmd-'+C4+'.service',
             'mmd-'+C4+'-score-v2-score.service')}
        drv=call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits').strip()
        vram=[int(m) for m in call('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits').splitlines()]
        req(not drv and vram and max(vram)<=172,'driver has active compute or unexplained remaining VRAM')
        proof=L_STOP/'e7-independent-cpu-readback.json'; lr=j(proof)
        req(h(proof)=='2f5926676f0086e0626db01e60954fc7c52099f577ffc208c70480e618bb419a'
            and lr['optimizer_slots_verified']==356,'wrong independently CPU-read L state')
        br=j(B_FIT/'resume-release.json')
        req(h(B_FIT/'resume-release.json')=='e08c887c9058a353e129d51c4663640a41e09f6cccbd30fe543ac61469ab601a'
            and h(B_PROOF)=='622ded8349cd43e5c5fec67863357ff385ab7df0897c68fd8fb2b2e5e162ad53'
            and br['epoch']==10 and br['updates']==7000 and j(B_PROOF)['original_resume_sha256']==br['sha256'],
            'wrong accepted B freeze/restart evidence')
        state=dict(pause='manual',release_fence=None,authorized_batch_terminal=True,shutdown_or_windows_switch_performed=False,
             queue_worker_and_idle_guard_not_stopped=True,
             gpu=dict(compute_apps=[],used_mib=vram,exclusive_lock_reacquired=True),cpu_replay_lock_reacquired=True,
             test_service_lifecycles=services,
             medoid=dict(state=j(med)['outcome'],sha256=h(med)),C4=dict(native=j(cg)['outcome'],native_sha256=h(cg),
                 score_outcome=scoring.get('outcome') if scoring else None,score_sha256=h(cs) if scoring else None),
             sealed_L_E7=readback_checkpoint(L_STOP/'preserved-e7-compact.ckpt',lr['sha256'],lr['bytes'],lr['inode']),
             sealed_B_E10=readback_checkpoint(B_FIT/'final-resume.pth',br['sha256'],br['bytes'],10498105),
             sealed_B_E10_native=readback_checkpoint(B_FIT/'final-native.pth',br['native_sha256'],504441400,10498104))
    print(json.dumps(state,indent=2,sort_keys=True))
if __name__=='__main__':main()
