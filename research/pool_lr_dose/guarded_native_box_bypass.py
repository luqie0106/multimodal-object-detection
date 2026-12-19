"""Native CPU service bootstrap for the authorized L E6 single bypass, not a scheduler."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path.home()/'projects/mmd'
UNIT='mmd-swinl-e6-native-box-bypass-20261219a.service'
LOCK=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
LIVE=ROOT/'runs/ops/training-queue/state.json'
AUTH='Sentinel_8d708ce5b8108191bdc1009cb4899072'
FILES=('guarded_native_box_bypass.py','run_native_box_bypass.py','native_box_bypass.py','flat_ingress.py','stage_trace.py')
BANK='1c5ef9c156c7dfece7247d63b826276967b7bd9fc9b0ed2384f3a9100142525e'


def require(ok, why):
    if not ok:raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_new(path, record):
    with path.open('x') as f:
        json.dump(record,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
        f.flush();os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def portable_protected_phase(folder,ready_sha):
    active_started=time.monotonic()
    ready=folder/'ready.json'
    require(not ready.is_symlink() and sha(ready)==ready_sha and
            os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('INVOCATION_ID')
            and os.sched_getaffinity(0)=={6} and Path.cwd()==ROOT,'native CPU Bootstrap only')
    r=json.loads(ready.read_bytes())
    require(r['approval']==AUTH and r['gpu_s']==0 and r['cpu_seconds']==720 and
            r['wall_seconds']==960 and r['ram_bytes']==4<<30 and r['disk_bytes']==int(.45*(1<<30))
            and r['source_bank_sha256']==BANK and set(r['source_files'])==set(FILES),'wrong signed limits')
    d=Path(__file__).resolve().parent
    for n,h in r['source_files'].items():require(sha(d/n)==h,'source changed: '+n)
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines()
                                  if x.startswith('0::'))
    require(cg.name==UNIT and (cg/'memory.swap.max').read_text().strip()=='0'
            and int((cg/'memory.max').read_text())==r['ram_bytes'],'resource cgroup not exact')
    require(subprocess.check_output(['systemctl','--user','is-active','mmd-cpu-sidecar-guard-20261217a.service'],
                              timeout=5,text=True).strip()=='active','original guard not active')
    with LOCK.open('r+b') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=json.loads(LIVE.read_bytes())
        require(not q.get('release_fence') and not any(x['status']=='running' for x in q['tasks']),
                'GPU/FIFO priority, do not start now')
        require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                        '--format=csv,noheader,nounits'],timeout=5,text=True).strip(),'driver has another user')
        out=folder/'diagnostic'
        permit=folder/'cpu-permit.json'
        write_new(permit,dict(approval=AUTH,invocation=os.environ['INVOCATION_ID'],
                source_bank_sha256=BANK,cpu_seconds=720,wall_seconds=960,ram_bytes=4<<30,
                disk_bytes=int(.45*(1<<30)),cuda=False,ready_sha256=ready_sha))
        start=time.monotonic()
        ret=subprocess.run([sys.executable,'-Bu',str(d/'run_native_box_bypass.py'),str(out),str(permit)],
                           cwd=ROOT,check=False).returncode
        stat=dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())
        result=out/'complete.json'
        measured=dict(cpu_s=int(stat['usage_usec'])/1e6,active_wall_child_s=time.monotonic()-start,
                 active_wall_s=time.monotonic()-active_started,
                 memory_peak_bytes=int((cg/'memory.peak').read_text()),
                 swap_peak_bytes=int((cg/'memory.swap.peak').read_text()))
        ok=(ret==0 and result.is_file() and measured['cpu_s']<=720
            and measured['active_wall_s']<=960 and not measured['swap_peak_bytes'])
        write_new(folder/'terminal.json',dict(outcome='COMPLETE' if ok else 'ENGINEERING_OR_RESOURCE_STOP',
            measurement=measured,child_exit=ret,results_sha256=sha(result) if ok else None,
            engineering_stop=(out/'stop.json').is_file(),no_auto_retry=True,gpu_s=0,historical_AP_reused_one_new_arm_only=True))
        return 0 if ok else 1


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('need frozen job root and ready SHA')
    folder=Path(sys.argv[1]);tag=sys.argv[2]
    try:
        code=portable_protected_phase(folder,tag)
    except Exception as exc:
        p=folder/'ready.json'
        if p.is_file() and not p.is_symlink() and sha(p)==tag and not (folder/'terminal.json').exists():
            write_new(folder/'terminal.json',dict(outcome='PROTECTED_CPU_STOP_NO_VERIFIED_OUTCOME',
                reason=repr(exc),no_auto_retry=True,scientific_result=False,gpu_s=0))
        raise
    raise SystemExit(code)
