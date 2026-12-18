"""Small read-only Linux adapter; never starts CUDA, systemd services or NVML jobs."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import subprocess
import time
from recovery import INV, ensure

PROPS=('Id','InvocationID','ControlGroup','ActiveState','SubState','MainPID','ControlPID',
       'Result','ExecMainCode','ExecMainStatus','KillMode','OOMPolicy')


def command(argv,timeout=8):
    return subprocess.run(argv,check=True,capture_output=True,encoding='utf-8',timeout=timeout).stdout


def show(unit,call=command):
    q=dict(line.split('=',1) for line in call(['systemctl','--user','show',unit,
            *[f'--property={p}' for p in PROPS]]).splitlines() if '=' in line)
    ensure(set(PROPS)<=q.keys() and q['Id']==unit,'Incomplete or wrong systemd unit readback')
    return q


def fields(path):
    return {k:int(v) for k,v in (s.split() for s in path.read_text().splitlines())}


def enroll(claim, q, cg_root=Path('/sys/fs/cgroup')):
    u=claim['unit']; rel=PurePosixPath(q.get('ControlGroup',''))
    ensure(q.get('Id')==u and INV.fullmatch(q.get('InvocationID','')) and rel.is_absolute()
           and '..' not in rel.parts and rel.name==u and q.get('KillMode')=='control-group'
           and q.get('OOMPolicy')=='kill' and q.get('ActiveState') in ('activating','active'),
           'Could not bind live independently owned cgroup/invocation')
    cg=cg_root.joinpath(*rel.parts[1:]); ensure(cg_root.resolve() in cg.resolve().parents,'Unsafe cgroup path')
    oom=fields(cg/'memory.events').get('oom_kill'); ensure(type(oom) is int,'No cgroup OOM accounting')
    return dict(unit=u,invocation=q['InvocationID'],cgroup=str(cg),control_group=str(rel),oom_kill_at_enroll=oom)


def terminal(enrolled,q,*,launcher_rc,accounting_complete,completion_artifact_verified=False,
             cancelled=False,driver_fault=False):
    # Capture before resetting/garbage collecting this exact transient unit. A
    # bare `systemctl ... not-found` is not proof of a finished invocation.
    ensure(q.get('Id')==enrolled['unit'] and q.get('InvocationID')==enrolled['invocation'] and
           q.get('ControlGroup','') in ('',enrolled['control_group']) and q.get('KillMode')=='control-group' and
           q.get('OOMPolicy')=='kill' and (q.get('ActiveState'),q.get('SubState')) in
           (('failed','failed'),('inactive','dead'),('active','exited')) and
           q.get('MainPID')==q.get('ControlPID')=='0','Missing exact unit terminal/zero-PID evidence')
    cg=Path(enrolled['cgroup'])
    code,status=int(q['ExecMainCode']),int(q['ExecMainStatus'])
    ensure(code in (1,2,3) and status>=0,'Unknown actual ExecMainCode/Status')
    killed=(code in (2,3)); ensure(not killed or status>0,'Invalid signal evidence')
    try:
        empty=fields(cg/'cgroup.events').get('populated')==0
        val=fields(cg/'memory.events').get('oom_kill')
        ensure(type(val) is int and val>=enrolled['oom_kill_at_enroll'],'Cgroup OOM evidence regressed')
        oom_kill=val>enrolled['oom_kill_at_enroll']
    except FileNotFoundError:
        # Kernel can remove a known zero-proc cgroup while manager still retains
        # authenticated terminal ExecMain metadata. OOMPolicy=kill still holds.
        ensure(not cg.exists(),'Incomplete live cgroup cleanup proof')
        empty=True;oom_kill=(q['Result']=='oom-kill')
    return dict(unit=enrolled['unit'],invocation=enrolled['invocation'],invocation_matched=True,
        terminal=True,kill_mode='control-group',cgroup_empty_verified=empty,owned_remaining_pids=0 if empty else -1,
        main_pid=0,control_pid=0,raw_exit_code=-status if killed else status,signal=status if killed else None,
        systemd_run_wait_rc=launcher_rc,result=q['Result'],cgroup_oom_kill=oom_kill,
        accounting_complete=accounting_complete,completion_artifact_verified=completion_artifact_verified,
        cancelled=cancelled,driver_fault=driver_fault)


@dataclass(frozen=True)
class Headroom:
    gpu_uuid: str
    max_idle_mib: int
    min_mem_available_kib: int
    max_full_memory_psi: float
    max_full_io_psi: float


def health_sample(p,call=command,proc=Path('/proc')):
    # Exact card and successful no-process inventory. No `empty_cache`, CUDA
    # context, GPU heartbeat kernel, reboot, or driver knob is performed.
    ensure(p.gpu_uuid.startswith('GPU-') and p.max_idle_mib>=0 and p.min_mem_available_kib>0 and
           p.max_full_memory_psi>0 and p.max_full_io_psi>0,'Use real approved idle/headroom thresholds')
    rows=list(csv.reader(call(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits']).splitlines(),skipinitialspace=True))
    ensure(all(len(row)==2 and row[0].startswith('GPU-') and row[1].isdigit() for row in rows),
           'Untrustworthy GPU identity/memory sample')
    dev=[int(v) for u,v in rows if u==p.gpu_uuid]; ensure(len(dev)==1,'Pinned physical GPU not found uniquely')
    jobs=list(csv.reader(call(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits']).splitlines(),skipinitialspace=True))
    ensure(all(len(row)==2 and row[0].startswith('GPU-') and row[1].isdigit() for row in jobs),
           'Malformed or unavailable GPU compute inventory')
    pids=[int(i) for u,i in jobs if u==p.gpu_uuid]
    def psi(d):return float(next(s.split()[1].split('=')[1] for s in (proc/'pressure'/d).read_text().splitlines() if s.startswith('full ')))
    available=int(next(s.split()[1] for s in (proc/'meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
    mm,io=psi('memory'),psi('io')
    return dict(ready=not pids and dev[0]<=p.max_idle_mib and available>=p.min_mem_available_kib
                  and 0<=mm<p.max_full_memory_psi and 0<=io<p.max_full_io_psi,
        uuid=p.gpu_uuid,used_mib=dev[0],compute_pids=pids,mem_available_kib=available,memory_psi=mm,io_psi=io)


def bounded_health(p, approved_guard, *, lock, stop_requested, call=command, proc=Path('/proc'),sleep=time.sleep):
    samples=[]
    for i in range(2):
        if stop_requested():return dict(ready=False,reason='Stop requested',samples=samples)
        lock()  # original FIFO descriptor held for both observations
        approved_guard()  # existing reserve/PSI/swap policy MUST remain active
        a=health_sample(p,call,proc);samples.append(a)
        if not a['ready']:break
        if i==0:sleep(2)
    return dict(ready=len(samples)==2 and all(x['ready'] for x in samples),samples=samples)
