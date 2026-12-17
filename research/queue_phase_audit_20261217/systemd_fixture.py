"""Failure injection against the real OWL CPU/ExecStopPost code, isolated from actual datasets/GPU."""
import fcntl,json,os,signal,subprocess as sp,sys,time
from pathlib import Path
import owl_pilot as o
from phase_contract import Journal,atomic,boot_id,mono,sha,require

ACTION,CASE,NAME,MODE=sys.argv[1:]
P=Path(CASE).resolve()
assert P.name.startswith('mmdq-fixture-') and str(P).startswith(('/tmp/','/var/tmp/'))
SEC=10**9
o.JOB=P
o.TAIL_UNIT=NAME
o.MODEL_UNIT='fixture-gpu.proof'
o.PROD=Path(sys.executable)
o.CPU_RAM=(32 if MODE=='oom' else 128)<<20
o.CAPS={'cpu_ns':18*SEC,'wall_ns':(13 if MODE=='wait-timeout' else 30)*SEC,
        'gpu_ns':5*SEC,'disk_bytes':25<<20}
o.FINISH_WALL=2*SEC
o.FINISH_CPU=SEC
o.J=Journal(P,P.name,o.FROZEN,o.CAPS,o.GPU_ASSETS,o.CPU_ASSETS)
if MODE!='real-lease':o.GUARD=P/'lease_fixture.py'
if MODE=='wait-timeout':o.GUARD_UNIT='mmd-nonexistent-lease-test.service'

def setup():
    for name in o.GPU_ASSETS.values():(P/name).write_text('valid native '+name)
    start=mono()
    atomic(P/'pilot-dispatch-pre.json',{'boot_id':boot_id(),'start_ns':start,
                'prep_cpu_ns':25_000,'dispatch_cpu_ns':10_000,'manifest':o.FROZEN,'unix_ns':time.time_ns()})
    o.J.prepare(start);o.J.claim('gpu',o.MODEL_UNIT,'1'*32)
    c={'cpu_ns':25_000,'gpu_ns':80_000,'wall_ns':500_000,'disk_bytes':130}
    j=o.J.gpu_ready(o.MODEL_UNIT,'1'*32,o.GPU_ASSETS,c,True)
    atomic(P/'pilot-gpu-release.json',{'invocation':'1'*32,'unit':o.MODEL_UNIT,'boot_id':boot_id(),
            'lock_hold_ns':80_000,'all_gpu_children_reaped':True,'cuda_empty_before_release':True,
            'native_seals':{k:v['sha256'] for k,v in j['assets'].items()}})
    (P/'lease_fixture.py').write_text("import sys,json,time; from pathlib import Path; n=sys.argv[2]; t=time.time(); Path(sys.argv[0]).with_name('state.json').write_text(json.dumps({'units': {n:{'cpus':[4],'memory_ceiling':4<<30,'swap_ceiling':0,'reserved_at':t}}})); print(json.dumps({'unit':n,'at':t,'active_reservations':[n]}))\n")
    if MODE=='reserve-exception':
        (P/'lease_fixture.py').write_text("print('not JSON')\n")
    if MODE=='reserve-timeout':
        (P/'lease_fixture.py').write_text("import time; time.sleep(12)\n")
    (P/'score.py').write_text("""import sys,os,signal,json,hashlib,time
from pathlib import Path
p=Path(__file__).parent
m=json.loads((p/'fixture-mode.json').read_text())['mode']
(p/'score-started').write_text(str(os.getpid()))
if m=='sigkill':os.kill(os.getppid(),signal.SIGKILL);time.sleep(20)
if m=='oom':
 a=bytearray(92<<20)
 for i in range(0,len(a),4096): a[i]=1
 raise RuntimeError('fixture did not hit memory.max')
if m in ('score-error','interrupt-stop'):raise RuntimeError('synthetic worker exception')
for f in ('joint.json.gz','gt-matches.json.gz'):(p/f).write_text(f)
def h(n):return hashlib.sha256((p/n).read_bytes()).hexdigest()
(p/'scores.json').write_text(json.dumps({'scores':dict.fromkeys(('W0','native','W0+OWL'),{}),
 'joint_sha':h('joint.json.gz'),'matches_sha':h('gt-matches.json.gz'),'frozen_native_sha':h('native.jsonl.gz')}))
""")
    atomic(P/'fixture-mode.json',{'mode':MODE})
if ACTION=='setup':setup()
elif ACTION=='tail':
    if MODE=='interrupt-ack':
        old=o.atomic
        def interrupted(path,body):
            if path.name=='pilot-handoff-accepted.json':
                path.with_suffix('.json.tmp').write_text('partial receipt never renamed')
                os.kill(os.getpid(),signal.SIGKILL)
            old(path,body)
        o.atomic=interrupted
    if MODE=='stale-ack':
        old=o.atomic
        def stale_ack(path,body):
            if path.name=='pilot-handoff-accepted.json':body={**body,'invocation':'a'*32,'pid':99999}
            old(path,body)
        o.atomic=stale_ack
    if MODE=='interrupt-terminal':
        original=o.record_complete
        def interrupted_complete(s):
            require(s['status']=='COMPLETE','fault must be after official phase terminal')
            os.kill(os.getpid(),signal.SIGKILL)
        o.record_complete=interrupted_complete
    o.cpu()
elif ACTION=='tail-stop':
    if MODE=='interrupt-stop' and not (P/'first-stop-interrupted').is_file():
        (P/'first-stop-interrupted').touch()
        os.kill(os.getpid(),signal.SIGKILL)
    o.tail_stop()
elif ACTION=='supervisor-resume':
    assert o.resume_original_tail()
    assert (P/'complete.json').is_file()

elif ACTION=='settler':
    end=time.monotonic()+8
    while time.monotonic()<end:
        a=o.accepted()
        if a:
            ready=P/'pilot-handoff-accepted.json'
            if MODE=='supervisor-killed':
                # The independent systemd service survives the original dispatcher being killed.
                os.kill(os.getpid(),signal.SIGKILL)
            atomic(P/'pilot-dispatch-settled.json',{'boot_id':boot_id(),'ack_sha':sha(ready),
                  'invocation':a['invocation'],'dispatch_post_cpu_ns':15_000,'gpu_release_sha':a['gpu_release_sha']})
            break
        if (P/'complete.json').is_file():break
        time.sleep(.055)
elif ACTION=='reconcile':
    o.reconcile()
elif ACTION=='fd-proof':
    grp,inv=o.my_group(NAME)
    dummy=P/'not-the-project-gpu.lock'
    o.GPU_LOCK=dummy
    with dummy.open('a+b') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert list(o.our_lock())==[os.getpid()]
        child=sp.Popen([sys.executable,'-c','import time; time.sleep(.6)'],pass_fds=(fd.fileno(),))
        try:o.child_fd(child.pid,fd.fileno(),grp,lock=dummy)
        except BaseException:child.kill();raise
        finally:child.wait(2)
        assert o.group_pids(grp)=={os.getpid()}
        with dummy.open('r+b') as other:
            try:fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise AssertionError('duplicate shared lock')
    assert list(o.our_lock())==[]
    with dummy.open('r+b') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(P/'fd-proof.json',{'fixture_lock':str(dummy),'invocation':inv,'child_pid':child.pid,'drained':True})
else:raise RuntimeError(ACTION)
