"""Single-attempt Dense GPU startup adapter, no CUDA or model imports."""
import csv
from pathlib import Path
import os
import subprocess


def _single(text, name):
    if len(text) != 1:
        raise RuntimeError(f'Unknown {name}')
    return text[0]


def prove_lock(fd, lock_path, expected, *, proc=Path('/proc'), pid=None):
    """Linux fdinfo attests this exact open FD, inode, process and write flock."""
    pid = os.getpid() if pid is None else pid
    if lock_path != expected or not os.path.samestat(os.fstat(fd), expected.stat()):
        raise RuntimeError('Dense lock path or inode mismatch')
    lines = (proc/str(pid)/'fdinfo'/str(fd)).read_text().splitlines()
    own = [v.split()[2:6] for v in lines if v.startswith('lock:')]
    if ['FLOCK', 'ADVISORY', 'WRITE', str(pid)] not in own:
        raise RuntimeError('Dense exact GPU lock FD has no live same-process write flock')


def proc_identity(proc, pid):
    place=proc/str(pid)
    s=(place/'stat').read_text()
    if int(s.split(' ', 1)[0])!=pid:
        raise RuntimeError('Process identity mismatch')
    cols=s[s.rindex(')')+2:].split()
    if cols[0] in ('Z','X','x'):
        raise RuntimeError('Dead CUDA process')
    cgroup=_single([line[3:] for line in (place/'cgroup').read_text().splitlines()
                    if line.startswith('0::')],'unified cgroup')
    return int(cols[1]), int(cols[19]), cgroup

def unit_fields(unit):
    fields=('ActiveState','MainPID','InvocationID','ControlGroup')
    cmd=['systemctl','--user','show',unit,*[y for z in fields for y in ('-p',z)]]
    a=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=8)
    q=dict(line.split('=',1) for line in a.stdout.splitlines() if '=' in line)
    if not all(k in q for k in fields):
        raise RuntimeError('Dense independent unit identity unavailable')
    return q


def prove_self(unit, app_path, *, proc=Path('/proc'), get_unit=unit_fields,
               pid=None, invocation=None):
    """No by-UID/group exemption; verify only the current GPU-owning process."""
    pid=os.getpid() if pid is None else pid
    inv=os.environ.get('INVOCATION_ID') if invocation is None else invocation
    observed=get_unit(unit)
    cg=observed['ControlGroup']
    main=int(observed['MainPID'])
    if (not inv or inv!=observed['InvocationID'] or observed['ActiveState']!='active'
            or not cg.startswith('/') or cg.rsplit('/',1)[-1]!=unit or main<2):
        raise RuntimeError('Unauthenticated Dense systemd invocation')
    if (not Path(app_path).is_absolute() or
            not os.path.samestat((proc/str(pid)/'exe').stat(),Path(app_path).stat())):
        raise RuntimeError('Named GPU executable does not identify Dense process')
    initial=proc_identity(proc,pid)
    curr=pid
    visited=set()
    while curr>1 and curr not in visited:
        visited.add(curr)
        parent,tick,local=proc_identity(proc,curr)
        if local!=cg:
            raise RuntimeError('GPU process escaped Dense independent cgroup')
        if curr==main:
            if (initial!=proc_identity(proc,pid) or get_unit(unit)!=observed):
                raise RuntimeError('Dense process or invocation changed during idle verification')
            return dict(pid=pid,start_ticks=initial[1],main_pid=main,control_group=cg,
                        invocation_id=inv,chain_length=len(visited))
        curr=parent
    raise RuntimeError('Dense process lacks ancestry to expected unit MainPID')


def verify_snapshot(snapshot, native_guard, prove, *, current_pid=None):
    """Original total-VRAM threshold still applies; remove only attributed own row."""
    pid=os.getpid() if current_pid is None else current_pid
    rows=snapshot['gpus']
    apps=snapshot['compute_processes']
    if type(apps) is not str or type(rows) is not list or not rows:
        raise RuntimeError('Incomplete native GPU snapshot')
    unknown=[]
    own=[]
    for line in apps.splitlines():
        data=next(csv.reader([line],skipinitialspace=True,strict=True))
        if len(data)!=3 or not data[0].strip().isdigit():
            raise RuntimeError('Malformed GPU compute application identity')
        p,cmd,memory=map(str.strip,data)
        if int(p)!=pid:
            unknown.append(line)
        else:
            mib=memory.removesuffix(' MiB')
            if not mib.isdigit() or not cmd or own:
                raise RuntimeError('Incomplete or duplicate Dense own-context record')
            own.append(dict(memory_mib=int(mib),**prove(cmd)))
    # Unchanged guard receives full VRAM rows and every unowned process.
    native_guard(rows,'\n'.join(unknown))
    return own


class OrderedGPU:
    def __init__(self, *, native_lock, native_snapshot, native_guard, prove_owner,
                 prove_fd, mark_acquired, cuda_limit, emit):
        self.native_lock=native_lock
        self.native_snapshot=native_snapshot
        self.native_guard=native_guard
        self.prove_owner=prove_owner
        self.prove_fd=prove_fd
        self.mark_acquired=mark_acquired
        self.cuda_limit=cuda_limit
        self.emit=emit
        self.lock=None
        self.admitted=False

    def acquire(self):
        if self.lock is not None:
            raise RuntimeError('Repeated Dense GPU lock acquisition')
        pair=self.native_lock()
        try:
            self.mark_acquired()
            self.prove_fd(*pair)
        except BaseException:
            os.close(pair[0])
            raise
        self.lock=pair
        return pair

    def snapshot(self, require_idle=True):
        if not require_idle:
            return self.native_snapshot(require_idle=False)
        if self.lock is None or self.admitted:
            raise RuntimeError('Dense idle check requires one held and unadmitted lock')
        self.prove_fd(*self.lock)
        # Ask original NVML path for full inventory, then reuse its own idle guard.
        before=self.native_snapshot(require_idle=False)
        credited=verify_snapshot(before,self.native_guard,self.prove_owner)
        self.prove_fd(*self.lock)
        cap=self.cuda_limit()  # First CUDA init when the process had no own context.
        self.admitted=True
        self.emit(dict(before=before,credited_own_only=credited,cap=cap,
                       strict_512_mib_total_preserved=True))
        return before
