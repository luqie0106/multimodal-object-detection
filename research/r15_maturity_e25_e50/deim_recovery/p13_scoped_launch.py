"""One owner-approved P13 CPU study, reusing the two-geometry-study guard."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

R=Path.home()/'projects/mmd'
D=Path(__file__).resolve().parent
GUARD=R/'runs/ops/cpu-sidecar-guard-20261217a'
SITE=R/'runs/research/clean1400-r20-geometry-backlog-20261218a-v2/site_guard.py'
SITE_SHA='7dc00bc2dea521712b9954ac877434cbb17dd80942bef241516c88497c4160ae'
UNIT='mmd-r15-deim-p13-seven-20261218a.service'
OWNER='Sentinel_e683a8d943d48191bb9b651c7ffb5c6f'
POLICY='Sentinel_36196c1e3a98819183fa1c7a2f4ff6dd'
CAP=2684354560
CPU=840
WALL=1080

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):return json.loads(Path(p).read_bytes())
def call(*args):return subprocess.run(args,check=True,capture_output=True,text=True,timeout=18).stdout
def site():
    if digest(SITE)!=SITE_SHA:raise ValueError('audited native opt-in code changed')
    spec=importlib.util.spec_from_file_location('read_only_pinned_geometry_guard',SITE)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    if m.MEM!=CAP or m.ALLOW!={f'mmd-clean1400-{k}-geometry-backlog-20261218a.service' for k in ('r20','r16')}:raise ValueError('upstream scope changed')
    # Local module only. Same reserve(), thresholds and supervision, no change
    # to existing files/units or authorization for another sidecar.
    m.ALLOW={UNIT}
    return m

def observed_progress(m,g,obs):
    a=rd(obs)
    g0,b,q,p=m.read_b(g)
    if a['epoch']!=p['epoch'] or p['update']-a['update']<150:
        raise ValueError('need ≥150 witnessed B updates in the same epoch')
    lo=(a['update']-1)%700; hi=(p['update']-1)%700
    measured=(p['wall_seconds']-a['wall_seconds'])/(p['update']-a['update'])
    if not 40<=lo<=480 or not 0<hi<=600 or not 0<measured<=1.12*a['epoch_step_seconds']:
        raise ValueError('B throughput unstable or comparison crosses a boundary')
    if time.time()-m.BP.stat().st_mtime>30:raise ValueError('B progress not current')
    return dict(before=a,latest=p,s_per_update=measured,updates=p['update']-a['update'])

def launch(pin,obs):
    z=rd(D/'deployment.json')
    if digest(D/'deployment.json')!=pin or z['owner']!=OWNER or z['resource_policy']!=POLICY or z['scope']!='ONLY_ONE_P13E2_SEVEN_FROZEN_ARMS':
        raise ValueError('wrong bound immutable scope')
    for n,h in z['source'].items():
        if digest(D/n)!=h:raise ValueError('wrong source digest: '+n)
    if D!=R/'runs/research/r15-deim-p13-seven-20261218a-v3':
        raise ValueError('requires separate isolated new run directory')
    if any((D/n).exists() for n in ('output','admitted.json','release.json','launch.json','service.log','terminal.json')):
        raise ValueError('single run only; previously claimed')
    if shutil.disk_usage(D).free<600_000_000:raise ValueError('insufficient output space')
    for kind in ('r20','r16'):
        u=R/'runs/research'/f'clean1400-{kind}-geometry-backlog-20261218a-v2'/'terminal.json'
        q=rd(u)
        if q['outcome']!='COMPLETE' or q['exit_code']!=0 or q['gpu_s']!=0:
            raise ValueError('R20/R16 priority dependency not proven')
    terminal=R/'runs/research/r15-maturity-deim-import-recovery-20261218a/complete.json'
    if digest(terminal)!='3cfa583531555fe6d1dc80c01a4fc742c839e81920eaeecdba2f3ae2bb462f4a':raise ValueError('certified endpoints missing')
    m=site();g=m.original()
    state=g.props(m.WATCH)
    if state['ActiveState']!='active' or int(state['MainPID'])<=0:raise ValueError('existing watchdog must be active')
    active=call('systemctl','--user','list-units','--type=service','--state=activating,running','--no-legend','--plain')
    for line in active.splitlines():
        if re.search(r'(p13-seven|r15.*(?:replay|score)|owl.*(?:replay|score)|clean1400-r(?:16|20)-geometry|lb.*medoid|forward\.service|h600.*score)',line,re.I):
            raise ValueError('another study or a native production/forward lane running')
    state=rd(R/'runs/ops/training-queue/state.json')
    for t in state['tasks']:
        if t['status']=='running' and '/runs/production/' in t['spec']['directory']:
            raise ValueError('approved production takes priority')
    snap=observed_progress(m,g,obs)
    lk=GUARD/'replay-heavy.lock'
    call('/usr/bin/flock','-n',str(lk),'/usr/bin/true')
    reservation=m.reserve(UNIT,g)
    try:
        g.atomic(D/'admitted.json',dict(**reservation,stable_same_epoch=snap,site_guard_sha256=SITE_SHA))
        rel=dict(action='single_p13_maturity_replay_no_production',source_sha256=digest(D/'p13_maturity_replay.py'),
           formal_sha256=digest(D/'p13_seven_formal.py'),input_terminal=digest(terminal),owner_authorization=OWNER,
           cpu_limit_s=CPU,wall_limit_s=WALL,memory_limit_bytes=CAP,deployment_sha256=pin,
           service_cgroup_path=f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}')
        g.atomic(D/'release.json',rel)
        cmd=['systemd-run','--user','--unit='+UNIT.removesuffix('.service'),'--working-directory='+str(R)]
        for p in ('CPUQuota=100%','CPUAffinity=6','AllowedCPUs=6','MemoryMax=2684354560','MemorySwapMax=0','RuntimeMaxSec=1080',
                 'LimitCPU=840','Nice=19','IOSchedulingClass=idle','KillMode=control-group','TimeoutStopSec=4',
                 'UMask=0077','StandardOutput=append:'+str(D/'service.log'),'StandardError=append:'+str(D/'service.log')):
            cmd+=['-p',p]
        cmd+=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
            'NUMEXPR_NUM_THREADS=1','NUMBA_NUM_THREADS=1','BLIS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','PYTHONNOUSERSITE=1',
            '/usr/bin/flock','-n',str(lk),'/usr/bin/python3','-Bu',str(D/'p13_scoped_launch.py'),'service']
        p=subprocess.run(cmd,check=True,capture_output=True,text=True)
        g.atomic(D/'launch.json',dict(unit=UNIT,scope=z['scope'],manifest=pin,source=z['source'],
                   launched_unix=time.time(),limits=dict(cpu_core_s=CPU,wall_s=WALL,memory_bytes=CAP,swap=0,gpu=0),
                   admission=reservation,systemd=p.stderr or p.stdout))
        print(p.stderr or p.stdout,flush=True)
    except BaseException:
        # Only clear our promise if systemd never acquired a process; never
        # stop or release any other unit on launch errors.
        with g.locked():
            w=g.load();u=g.props(UNIT)
            if UNIT in w['units'] and u['ActiveState'] in ('inactive','failed') and int(u['MainPID'])==0:
                del w['units'][UNIT];g.atomic(GUARD/'state.json',w)
        raise

def service():
    m=site();g=m.original();cfg=rd(D/'release.json')
    if not os.environ.get('INVOCATION_ID') or digest(D/'deployment.json')!=cfg['deployment_sha256']:
        raise ValueError('systemd identity or exact manifest missing')
    for n,h in rd(D/'deployment.json')['source'].items():
        if digest(D/n)!=h:raise ValueError('wrong deployed source '+n)
    start=time.monotonic()
    argv=[str(R/'runs/ops/r45-production-20261207/prodenv/bin/python'),'-Bu',str(D/'p13_seven_formal.py'),
        '--release',str(D/'release.json'),'--out',str(D/'output')]
    rc=m.supervise(D,subprocess.Popen(argv))
    cg=Path('/sys/fs/cgroup')/cfg['service_cgroup_path'].lstrip('/')
    final=D/'output/complete.json'
    result=D/'output/terminal.json'
    out=dict(exit_code=rc,outcome=('COMPLETE' if rc==0 and final.is_file() else 'RESOURCE_STOP' if (D/'guard-stop.json').is_file() else 'ENGINEERING_OR_RESOURCE_STOP'),
             cpu_core_s=g.kv(cg/'cpu.stat')['usage_usec']/1e6,elapsed_wall_s=time.monotonic()-start,
             memory_peak_bytes=int((cg/'memory.peak').read_text()),swap_peak_bytes=int((cg/'memory.swap.peak').read_text()),
             invocation=os.environ['INVOCATION_ID'],gpu=0,cgroup_events=g.kv(cg/'memory.events'),
             result_sha256=digest(final) if final.is_file() else None,inner_terminal=rd(result) if result.is_file() else None)
    g.atomic(D/'terminal.json',out);print(json.dumps(out),flush=True)
    return rc if rc!=0 or final.is_file() else 76

if __name__=='__main__':
    if sys.argv[1:]==['service']:raise SystemExit(service())
    if len(sys.argv)==4 and sys.argv[1]=='launch':launch(sys.argv[2],sys.argv[3])
    else:raise SystemExit('launch <manifest SHA> <B prior progress snapshot> | service')
