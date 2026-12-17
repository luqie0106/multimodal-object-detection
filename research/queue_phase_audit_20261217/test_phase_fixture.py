"""Synthetic fake stages, used only under TemporaryDirectory by test_phases."""
import fcntl,json,os,subprocess as sp,sys,time
from pathlib import Path
from test_phases import fresh,COST,publish
from phase_contract import atomic,mono
mode=sys.argv[1];t=Path(sys.argv[2]);d=t/'study'
def try_lock():
    f=(t/'fake.gpu.lock').open('a+')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit(75)
    return f

if mode=='try_gpu':
    with try_lock():pass
elif mode=='gpu_attach':
    j=fresh(d)
    with try_lock():
        assert j.claim('gpu','test.gpu','0'*32)
        (d/'native').write_text('sealed native before GPU lock releases')
    j.gpu_ready('test.gpu','0'*32,{'native':'native'},COST,True)
    with (t/'sidecar.log').open('w') as f:
        sp.Popen([sys.executable,'-B',__file__,'cpu_tail',str(t)], stdout=f,stderr=sp.STDOUT,start_new_session=True)
    deadline=time.monotonic()+5
    while j.read()['status']!='CPU_RUNNING' and time.monotonic()<deadline:time.sleep(.01)
    assert j.read()['status']=='CPU_RUNNING'
elif mode=='cpu_tail':
    j=fresh(d); j.verified_inputs({'native'})
    assert j.claim('cpu','test.cpu','1'*32)
    deadline=time.monotonic()+10
    while not (d/'score.release').exists() and time.monotonic()<deadline:time.sleep(.01)
    assert (d/'score.release').is_file()
    (d/'report').write_text('full score')
    s=j.terminal('cpu','test.cpu','1'*32,'COMPLETE',{'report':'report'},{**COST,'gpu_ns':0},True,'complete')
    atomic(d/'formal.complete',{'status':s['status'],'completed_ns':mono()})
elif mode=='next_gpu':
    with try_lock():
        assert fresh(d).read()['status']=='CPU_RUNNING'
        atomic(t/'next.receipt',{'acquired_ns':mono()})
else: raise ValueError(mode)
