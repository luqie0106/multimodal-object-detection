"""Sequential Linux/systemd user-unit fault injections with synthetic files and zero GPU."""
from concurrent.futures import ThreadPoolExecutor
import json,os,subprocess as sp,sys,tempfile,time
from pathlib import Path
from phase_contract import atomic,sha

H=Path(__file__).resolve().parent
SCRIPT=H/'systemd_fixture.py'
PY=sys.executable
MODES=('real-lease','wait-timeout','reserve-exception','reserve-timeout','score-error','sigkill',
       'oom','interrupt-ack','stale-ack','interrupt-terminal','interrupt-stop','supervisor-killed')

def run(*cmd, timeout=8):
    return sp.run(list(map(str,cmd)),capture_output=True,text=True,timeout=timeout)
def unit(name):
    q=run('systemctl','--user','show',name,'-p','ActiveState','-p','MainPID','-p','Result',
                         '-p','ControlGroup','-p','ExecMainStatus','-p','InvocationID')
    return dict(x.split('=',1) for x in q.stdout.splitlines())
def fixture(mode,action,p,name):
    return [PY,'-Bu',SCRIPT,action,p,name,mode]
def start(p,name,mode,action,stop=False):
    cap='32M' if mode=='oom' else '128M'
    props=['-p','Nice=19','-p','IOSchedulingClass=idle','-p','CPUQuota=100%','-p','MemoryMax='+cap,
           '-p','MemorySwapMax=0','-p','KillMode=control-group','-p','TimeoutStopSec=8s',
           '-p','RuntimeMaxSec=25s','-p','CPUAccounting=yes','-p','MemoryAccounting=yes',
           '-p','StandardOutput=append:'+str(p/'service.log'),'-p','StandardError=append:'+str(p/'service.log')]
    if stop:
        cmd=' '.join(map(str,fixture(mode,'tail-stop',p,name)))
        props+=['-p','ExecStopPost=-'+cmd,'-p','ExecStopPost='+cmd]
    return run('systemd-run','--user','--unit='+name,'--service-type=exec','--working-directory='+str(p),
               '--setenv=CUDA_VISIBLE_DEVICES=',*props,*fixture(mode,action,p,name))
def one(mode):
    p=Path(tempfile.mkdtemp(prefix='mmdq-fixture-',dir='/var/tmp'))
    name='mmd-owl-pilot-test-'+mode+'-'+str(os.getpid())+'.service'
    assert run(*fixture(mode,'setup',p,name)).returncode==0
    before=sha(p/'native.jsonl.gz')
    started=start(p,name,mode,'tail',True)
    assert started.returncode==0,started.stderr
    settle=run(*fixture(mode,'settler',p,name),timeout=10)
    if mode=='supervisor-killed':
        # Rebuild the original dispatch branch while the real tail unit is still active.
        recovered=run(*fixture(mode,'supervisor-resume',p,name),timeout=21)
        assert recovered.returncode==0,recovered.stderr
    cutoff=time.monotonic()+27
    while time.monotonic()<cutoff:
        s=unit(name)
        if s.get('ActiveState') not in ('active','activating','deactivating') and (p/'complete.json').is_file():break
        time.sleep(.15)
    assert (p/'complete.json').is_file(), (mode,s,(p/'service.log').read_text())
    c=json.loads((p/'complete.json').read_text())
    wanted={'real-lease':'COMPLETE','wait-timeout':'DEPENDENCY_UNMET','interrupt-terminal':'COMPLETE','interrupt-stop':'FAILED'}.get(mode,'FAILED')
    assert c['phase_outcome']==wanted,(mode,c,(p/'service.log').read_text())
    assert sha(p/'native.jsonl.gz')==before
    assert (p/'score-started').is_file()==(mode in ('real-lease','score-error','sigkill','oom','interrupt-terminal','interrupt-stop'))
    if mode=='real-lease':
        assert (p/'pilot-cpu-lease.json').is_file()
        lease=json.loads((p/'pilot-cpu-lease.json').read_text())['lease']
        assert lease['active_reservations'] and lease['unit']==name
    if mode in ('oom','sigkill','interrupt-ack','interrupt-terminal','interrupt-stop'):assert s.get('Result') in ('oom-kill','signal','exit-code'),s
    if mode=='oom':
        events=dict(x.split() for x in json.loads((p/'pilot-cpu-stop-sample.json').read_text())['memory_events'].splitlines())
        assert int(events['oom_kill'])>0,events
    if mode=='interrupt-stop':assert (p/'first-stop-interrupted').is_file() and s.get('Result')=='exit-code'
    if mode=='stale-ack':assert not (p/'pilot-dispatch-settled.json').exists() and c['resources_partly_unknown']
    if mode=='interrupt-ack':assert not (p/'pilot-handoff-accepted.json').exists() and c['resources_partly_unknown']
    if mode=='supervisor-killed':assert settle.returncode==-9 and not (p/'pilot-dispatch-settled.json').exists() and c['resources_partly_unknown']
    # Reconstruct terminal publication without any producer rerun and assert byte equality.
    old=sha(p/'complete.json')
    (p/'complete.json').rename(p/'pre-reconcile.complete')
    rec=run(*fixture(mode,'reconcile',p,name))
    assert rec.returncode==0 and sha(p/'complete.json')==old,rec.stderr
    # Conflicting terminal publication must be rejected, not overwritten.
    (p/'complete.json').rename(p/'preserved.complete')
    atomic(p/'complete.json',{'outcome':'foreign'})
    fake=sha(p/'complete.json')
    rec=run(*fixture(mode,'reconcile',p,name))
    assert rec.returncode!=0 and sha(p/'complete.json')==fake
    assert s['MainPID']=='0',s
    return {'case':mode,'terminal':c['phase_outcome'],'systemd_result':s.get('Result'),
            'resources_unknown':c['resources_partly_unknown'],'native_reused_sha':before,
            'cpu_core_s_lower_bound':c['cpu_core_s_lower_bound'],'terminal_republication_exact':True,'fixture':str(p)}
def fd_path():
    p=Path(tempfile.mkdtemp(prefix='mmdq-fixture-',dir='/var/tmp'))
    name='mmd-owl-pilot-test-fd-'+str(os.getpid())+'.service'
    q=start(p,name,'fd','fd-proof');assert q.returncode==0,q.stderr
    for _ in range(20):
        if (p/'fd-proof.json').exists():break
        time.sleep(.2)
    assert (p/'fd-proof.json').exists(),(p/'service.log').read_text()
    return {'case':'real systemd cgroup + inherited fake lock FD + child drained',**json.loads((p/'fd-proof.json').read_text())}
if __name__=='__main__':
    # Run one at a time. No actual shared project lock, no data/weights and no CUDA.
    for m in (sys.argv[1:] or MODES):print(json.dumps(one(m),ensure_ascii=False),flush=True)
    print(json.dumps(fd_path(),ensure_ascii=False),flush=True)
