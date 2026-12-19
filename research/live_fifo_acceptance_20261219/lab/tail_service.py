"""Audited zero-GPU tail fixture. Actual independent CPU service and file lease."""
import fcntl,json,os,sys,time
from pathlib import Path
LAB=Path(__file__).resolve().parent
R=Path.home()/'projects/mmd'
LEASE=R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
UNIT='mmd-native-fifo-acceptance-20261219a-protected-tail.service'
d=Path(sys.argv[1]).resolve()
assert d.is_relative_to(LAB) and os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert 'MMD_GPU_LOCK_FD' not in os.environ and 'MMD_QUEUE_RUN_TOKEN' not in os.environ
cg=Path('/sys/fs/cgroup')/next(l[3:].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
assert cg.name==UNIT and os.sched_getaffinity(0)=={6}
assert int((cg/'memory.max').read_text())==128*(1<<20) and int((cg/'memory.swap.max').read_text())==0
m,p=(cg/'cpu.max').read_text().split()
assert (int(m)*4)==int(p)
with LEASE.open('r+b') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending=d/'.tail-active.pending'
    with pending.open('x') as x:
        json.dump(dict(pid=os.getpid(),invocation=os.environ['INVOCATION_ID'],service=UNIT,cgroup=str(cg),cpu=6,
            replay_flock_held=True,device_hidden=True),x);x.flush();os.fsync(x.fileno())
    os.link(pending,d/'tail-active.json');pending.unlink()
    fs=os.open(d,os.O_DIRECTORY)
    try:os.fsync(fs)
    finally:os.close(fs)
    begin=time.monotonic()
    while not (d/'exit-tail.request').is_file():
        if time.monotonic()-begin>35:raise TimeoutError('explicit fixture stop did not arrive')
        time.sleep(.05)
    with (d/'tail-real-exit.json').open('x') as x:
        json.dump(dict(real_exit_code=23,pid=os.getpid(),invocation=os.environ['INVOCATION_ID']),x)
        x.flush();os.fsync(x.fileno())
raise SystemExit(23)
