"""Tiny real failure-injection commands. No application data, GPU or existing units."""
import fcntl,hashlib,json,os,resource,signal,subprocess,sys,time
from pathlib import Path

LAB=Path(__file__).resolve().parent
PREFIX='mmd-native-fifo-acceptance-20261219a'
GUARD=['-pMemoryMax=512M','-pMemorySwapMax=0','-pCPUQuota=100%','-pCPUAffinity=7',
       '-pIOSchedulingClass=idle','-pNice=19','-pKillMode=control-group',
       '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1']

def write(p,data):
    with p.open('x') as f:
        json.dump(data,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def do(*cmd,**kw):return subprocess.run(cmd,text=True,capture_output=True,timeout=10,**kw)
def show(unit):
    r=do('systemctl','--user','show',unit,'-pResult','-pActiveState','-pSubState','-pMainPID','-pControlPID','-pInvocationID','-pControlGroup','-pExecMainStatus','-pLoadState')
    z=dict(l.split('=',1) for l in r.stdout.splitlines() if '=' in l)
    assert r.returncode==0 or z.get('LoadState')=='not-found' and z.get('MainPID')=='0',(r.returncode,r.stderr,z)
    return z
def start(name,*extra):
    unit=PREFIX+'-'+name+'.service'
    assert show(unit)['MainPID']=='0'
    return unit,do('systemd-run','--user','--unit='+unit.removesuffix('.service'),*GUARD,*extra)

def tail_actual(wait_until_started=False):
    name=PREFIX+'-protected-tail.service'
    if wait_until_started:
        deadline=time.monotonic()+4
        while not (LAB/'tail-case/tail-active.json').is_file() and time.monotonic()<deadline:time.sleep(.04)
    t=json.loads((LAB/'tail-case/tail-active.json').read_text());u=show(name)
    assert u['ActiveState']=='active' and t['pid']==int(u['MainPID']) and t['invocation']==u['InvocationID']
    assert str(Path('/sys/fs/cgroup')/u['ControlGroup'].lstrip('/'))==t['cgroup'] and t['replay_flock_held']
    lock=Path.home()/'projects/mmd/runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
    with lock.open('r+b') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise AssertionError('declared tail does not have its actual application lease')
    return t
def tail_cases(mode,out,t):
    if mode=='registered-main-ok':
        name=PREFIX+'-protected-tail.service'
        r=do('systemd-run','--user','--unit='+name.removesuffix('.service'),'-pType=exec','-pCPUAffinity=6','-pAllowedCPUs=6',
           '-pCPUQuota=25%','-pMemoryMax=128M','-pMemorySwapMax=0','-pNice=19','-pIOSchedulingClass=idle',
           '-pRuntimeMaxSec=40s','-pKillMode=control-group','--setenv=CUDA_VISIBLE_DEVICES=',
           '--setenv=PYTHONDONTWRITEBYTECODE=1','/usr/bin/python3','-Bu',str(LAB/'tail_service.py'),str(LAB/'tail-case'))
        assert r.returncode==0,(r.returncode,r.stderr)
        write(t,dict(outcome='COMPLETE',exit_code=0,tail=tail_actual(True)))
        return 0
    if mode=='registered-main-baseline-ok':
        write(t,dict(outcome='COMPLETE',exit_code=0,tail=tail_actual()))
        return 0
    if mode=='registered-main-nonzero':
        write(t,dict(outcome='ENGINEERING_STOP',exit_code=37,tail=tail_actual()))
        return 37
    if mode=='registered-main-timeout':
        b=tail_actual()
        unit,r=start('registered-timeout','--wait','--pipe','-pRuntimeMaxSec=1s','-pTimeoutStopSec=1s','/usr/bin/sleep','15')
        s=show(unit);a=tail_actual()
        assert r.returncode and s['Result']=='timeout' and s['MainPID']==s['ControlPID']=='0' and a==b
        write(out/'systemd-timeout.json',dict(returncode=r.returncode,unit=unit,properties=s))
        write(t,dict(outcome='ENGINEERING_STOP',exit_code=r.returncode,tail=a))
        return r.returncode
    if mode=='tail-exit':
        b=tail_actual();(LAB/'tail-case/exit-tail.request').touch(exist_ok=False)
        end=time.monotonic()+4
        name=PREFIX+'-protected-tail.service'
        while time.monotonic()<end:
            e=show(name)
            if e['MainPID']==e['ControlPID']=='0' and e['ActiveState']=='failed':break
            time.sleep(.08)
        loc=(Path('/sys/fs/cgroup')/e['ControlGroup'].lstrip('/')/'cgroup.events') if e['ControlGroup'] else None
        drain=loc is None or not loc.exists() or 'populated 0' in loc.read_text().splitlines()
        assert e['MainPID']==e['ControlPID']=='0' and e['ExecMainStatus']=='23' and drain,e
        u=json.loads((LAB/'tail-case/tail-real-exit.json').read_text())
        assert u['pid']==b['pid'] and u['real_exit_code']==23 and u['invocation']==b['invocation']
        with (Path.home()/'projects/mmd/runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('r+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(f,fcntl.LOCK_UN)
        write(t,dict(outcome='COMPLETE',exit_code=0,real_independent_tail_failure=u,unit_terminal=e,actual_cgroup_unpopulated=drain,replay_released=True))
        return 0
    raise ValueError(mode)

def ckpt_write(out,epoch,broken):
    # The exact deployed save()/independent()/announce() implements the
    # real Torch file publication and validation. This is a synthetic payload,
    # never evidence of an actual detector's numerical recovery.
    path=Path.home()/'projects/mmd/runs/research/ecdet-x-context-paired-20261219a-r1/source'
    sys.path.insert(0,str(path))
    import checkpoint
    import torch
    from fit import contract,fraction
    assert not torch.cuda.is_initialized() and not os.getenv('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    assert checkpoint.sha(path/'checkpoint.py')=='1f63f0c1ae36c82680893c7bcfa688c957745c73b66764144343826ae58252ea'
    b=contract()['base_learning_rates'];u=epoch*700
    model={f'demo{i:04d}':torch.zeros(2050 if i==0 else 3) for i in range(775)}
    ema={k:v.clone() for k,v in model.items()};i=0;groups=[]
    for g,count in enumerate((56,109,131,229,6,5)):
        groups.append({'params':list(range(i,i+count)),'lr':b[g]*fraction(min(u,1399))});i+=count
    r=torch.Generator().manual_seed(12).get_state()
    payload={'last_epoch':epoch-1,'arm':'ORDINARY','next_update':u,
      'model':model,'ema':{'module':ema,'updates':u},
      'optimizer':{'param_groups':groups,'state':{0:dict(step=torch.tensor(float(u)),exp_avg=torch.zeros(8),exp_avg_sq=torch.ones(8))}},
      'rng':dict(python=(0,),numpy=(0,),torch_cpu=r,torch_cuda=[torch.zeros(2,dtype=torch.uint8)],train_loader_generator=r),
      'schedule':'fixed: index equals next_update','base_learning_rates':b,
      'contract_sha256':checkpoint.sha(path/'train_contract.json'),'parent_sha256':contract()['initialization_file_sha256']}
    if broken:
        signal.signal(signal.SIGXFSZ,signal.SIG_DFL)
        resource.setrlimit(resource.RLIMIT_FSIZE,(4096,4096)) # actual kernel write interruption
    proof=checkpoint.save(torch,out,'ORDINARY',epoch,payload)
    checkpoint.announce(out,'ORDINARY',proof)

def ckpt_read(out):
    path=Path.home()/'projects/mmd/runs/research/ecdet-x-context-paired-20261219a-r1/source'
    sys.path.insert(0,str(path))
    import checkpoint
    x=checkpoint.independent(out/'latest.pth','ORDINARY')
    assert x['epoch']==1 and x['updates']==700 and x['cuda_initialized'] is False
    assert os.path.samestat((out/'latest.pth').stat(),(out/'epoch-1.pth').stat()) and not (out/'epoch-2.pth').exists()
    print(json.dumps(x),flush=True)

if __name__=='__main__':
    mode=sys.argv[1]; out=Path(sys.argv[2]).resolve()
    assert out.is_relative_to(LAB) and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if mode in ('ckpt1','ckpt2','ckpt-read'):
        if mode=='ckpt-read':ckpt_read(out)
        else:ckpt_write(out,1 if mode=='ckpt1' else 2,mode=='ckpt2')
        raise SystemExit
    t=out/'terminal.json'
    if mode in ('registered-main-ok','registered-main-baseline-ok','registered-main-nonzero','registered-main-timeout','tail-exit'):
        raise SystemExit(tail_cases(mode,out,t))
    if mode=='nonzero':
        write(t,dict(outcome='ENGINEERING_STOP',exit_code=37,case=mode));raise SystemExit(37)
    if mode=='optional-report':
        write(t,dict(outcome='ENGINEERING_STOP',exit_code=19,case=mode,role='noncritical_optional_report'))
        raise SystemExit(19)
    if mode=='timeout':
        unit,r=start('timeout','--wait','--pipe','-pRuntimeMaxSec=1s','-pTimeoutStopSec=1s','/usr/bin/sleep','15')
        s=show(unit)
        assert r.returncode not in (0,None) and s['Result']=='timeout' and s['MainPID']==s['ControlPID']=='0',(r,s)
        write(out/'systemd-timeout.json',dict(returncode=r.returncode,unit=unit,properties=s,stderr=r.stderr))
        write(t,dict(outcome='ENGINEERING_STOP',exit_code=r.returncode,case=mode))
        raise SystemExit(r.returncode)
    if mode=='leak':
        unit,r=start('leak','-pRuntimeMaxSec=35s','-pTimeoutStopSec=1s','/usr/bin/sleep','30')
        s=show(unit)
        assert r.returncode==0 and int(s['MainPID'])>0 and s['ActiveState']=='active', (r,s)
        p=Path('/sys/fs/cgroup')/s['ControlGroup'].lstrip('/')/'cgroup.events'
        assert 'populated 1' in p.read_text().splitlines()
        write(out/'populated-detached-unit.json',dict(unit=unit,properties=s,cgroup_events=p.read_text()))
        write(t,dict(outcome='COMPLETE',exit_code=0,case=mode,wrapper_only_loss_of_child_tracking=True));raise SystemExit
    assert mode in ('after-only','blocked-artifact','after-report','after-drain','after-tail-exit')
    write(t,dict(outcome='COMPLETE',exit_code=0,case=mode))
