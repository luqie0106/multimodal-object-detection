"""CPU/mock of dispatch contracts plus actual independent tiny systemd faults."""
import contextlib,fcntl,json,os,sys,tempfile,types,subprocess
from pathlib import Path
import isolate as I

ok=dict(uuid='GPU-valid',gpu_used_MiB=0,compute_apps=[],MemAvailable_bytes=11*I.GIB,SwapFree_bytes=12*I.GIB)
success=dict(outcome='ADMITTED_NOT_LONG_TRAIN',updates=2)
class Clock:
    now=0.
    @classmethod
    def monotonic(cls):return cls.now
    @classmethod
    def sleep(cls,n):cls.now+=n
class P:
    def __init__(self,rc,timeout):self.rc=rc;self.timeout=timeout;self.done=False
    def wait(self,timeout=None):
        if self.timeout:
            self.timeout=False
            Clock.now=I.WORK_SECONDS
            raise subprocess.TimeoutExpired('mock',timeout)
        self.done=True;return self.rc
    def poll(self):return self.rc if self.done else None
    def kill(self):self.done=True
def model_case(typename,rc,st,expected,recover=True,timeout=False,keep_children=False,receipt=None,attempts=None):
    p=P(rc,timeout)
    initial={'ActiveState':'inactive'}
    stage={'n':0,'stop_called':0,'probe_started':False}
    def unitstat():
        stage['n']+=1
        if stage['n']==1:return initial
        return st
    def popen(args):
        stage['probe_started']=True
        assert f'OOMPolicy=kill' in args and 'KillMode=control-group' in args
        if receipt is not None or attempts is not None:I.OUT.mkdir()
        if receipt is not None:(I.OUT/'service-result.json').write_text(json.dumps(receipt))
        if attempts is not None:(I.OUT/'attempts.json').write_text(json.dumps(attempts))
        return p
    def check():
        if not stage['probe_started'] or recover:return ok
        raise RuntimeError('mock driver failure')
    def call(*a,**kw):stage['stop_called']+=1
    Clock.now=0.
    with tempfile.TemporaryDirectory() as d:
        base=Path(d)
        old=(I.OUT,I.LOCK,I.time,I.unitstat,I.gpu_snapshot,I.subprocess,I.call,I.empty_cgroup,I.retain_until_empty)
        I.OUT=base/'result';I.LOCK=base/'test.lock';I.time=Clock
        I.unitstat=unitstat;I.gpu_snapshot=check
        I.subprocess=types.SimpleNamespace(Popen=popen,TimeoutExpired=subprocess.TimeoutExpired)
        I.call=call;I.empty_cgroup=lambda q:not keep_children
        def quarantine(stop,cgroups):
            assert json.loads((I.OUT/'complete.json').read_text())['lock_held_for_unverified_cgroup'] is True
            # Simulate later kernel cleanup. No new GPU attempt.
            I.empty_cgroup=lambda q:True
        I.retain_until_empty=quarantine
        with I.LOCK.open('a+') as f:
            os.environ['MMD_GPU_LOCK_FD']=str(f.fileno())
            code=I.run()
        x=json.loads((I.OUT/'complete.json').read_text())
        assert x['failure_reason']==expected and code==int(not recover or keep_children),(x,code)
        assert x['independent_task_may_continue']==(recover and not keep_children)
        if timeout:assert x['service_returncode'] is None
        if 'ControlGroup' in st and keep_children:assert stage['stop_called']==2
        (I.OUT,I.LOCK,I.time,I.unitstat,I.gpu_snapshot,I.subprocess,I.call,I.empty_cgroup,I.retain_until_empty)=old
        print('dispatch',typename,code,x['outcome'],x['failure_reason'])

def mock():
    assert I.caps(14*I.GIB,20*I.GIB)==(8*I.GIB,12*I.GIB,8*I.GIB)
    assert I.caps(8*I.GIB,9*I.GIB)==(int(5.5*I.GIB),6*I.GIB,7*I.GIB)
    assert I.large_after(11*I.GIB,11*I.GIB,4*I.GIB,10*I.GIB,.0)==int(11.5*I.GIB)
    assert I.large_after(12*I.GIB,12*I.GIB,4*I.GIB,10*I.GIB,.0)==12*I.GIB
    assert I.large_after(11*I.GIB,11*I.GIB,4*I.GIB,10*I.GIB,.3)==11*I.GIB
    assert I.overloaded(int(1.4*I.GIB),7*I.GIB,0.)
    assert not I.overloaded(int(2.1*I.GIB),3*I.GIB,0.)
    try:I.caps(4*I.GIB,10*I.GIB)
    except AssertionError:pass
    else:raise AssertionError('memory floor failed')
    base=dict(ActiveState='failed')
    model_case('success',0,dict(ActiveState='inactive'),None,receipt=success)
    model_case('operator exception',1,base,'PROBE_EXCEPTION',receipt={'error':'operation'})
    model_case('CUDA OOM',1,base,'CUDA_OOM',receipt={'error':'OOM'},attempts=[dict(status='OOM')])
    model_case('system OOM',137,dict(base,Result='oom-kill'),'CGROUP_OOM')
    model_case('SIGKILL',137,dict(base,ExecMainStatus='9'),'SIGKILL')
    model_case('timeout',1,base,'TIMEOUT',timeout=True)
    model_case('still populated despite stop',137,dict(ActiveState='active',ControlGroup='/test-dangerous'),'DRIVER_OR_RESOURCE_UNVERIFIED',keep_children=True)
    model_case('GPU query failed',1,base,'DRIVER_OR_RESOURCE_UNVERIFIED',recover=False)

def actual():
    # All tests use CPU-only processes in stand-alone throwaway userspace units.
    # The production worker and GPU lock are not touched by this branch.
    tests={
      'ok':('print("ok")','success',[]),
      'exception':('raise RuntimeError("sentinel")','exit-code',[]),
      'sigkill':('import os,signal;os.kill(os.getpid(),signal.SIGKILL)','signal',[]),
      'timeout':('import subprocess,time,sys;subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"]);time.sleep(30)','timeout',['-p','RuntimeMaxSec=1']),
      'oom':('x=bytearray(128<<20);print(len(x))','oom-kill',['-p','MemoryMax=32M']),
    }
    for k,(code,expect,extras) in tests.items():
        u='mmd-codino-isolation-cpu-'+k+'-'+str(os.getpid())
        child="import pathlib;print(pathlib.Path('/proc/self/cgroup').read_text().strip(),flush=True);"+code
        try:
            pr=subprocess.run(['systemd-run','--user','--wait','--pipe','--unit='+u,'--service-type=exec',
                 '-p','OOMPolicy=kill','-p','KillMode=control-group','-p','MemorySwapMax=0',
                 '-p','Nice=19','-p','TimeoutStopSec=2','-p','Restart=no',*extras,
                 '--setenv=CUDA_VISIBLE_DEVICES=','/usr/bin/python3','-c',child],
                 timeout=8,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            text=pr.stdout.splitlines()
            assert text and text[0].startswith('0::'),(k,pr.stdout,pr.stderr)
            cp=text[0].split('::')[-1]
            ours=Path('/proc/self/cgroup').read_text().strip().split('::')[-1]
            assert cp!=ours
            st=I.unitstat(u+'.service')
            if k=='ok':assert pr.returncode==0
            else:assert st.get('Result')==expect or expect in pr.stderr,(st,pr.stderr)
            assert I.drained(st,{cp}),(k,st)
            print('systemd CPU',k,'rc',pr.returncode,'result',st.get('Result',expect),'drained',I.drained(st,{cp}))
        finally:
            I.call('systemctl','--user','reset-failed',u+'.service',ok=False)
if __name__=='__main__':
    mock()
    actual()
