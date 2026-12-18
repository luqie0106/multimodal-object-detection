"""Opt-in for newly sealed recovery units. Never mutates the worker or running services."""
import contextlib, fcntl, json, os, time
from pathlib import Path

G = 1 << 30
M = 1 << 20
FLOOR = 3 * G
EMERGENCY = 2 * G
MAX_MEMORY = 10 * G
MAX_SWAP = 4 * G
SWAP_RESERVE = 2 * G
ROOT = Path(__file__).resolve().parent
SIDECARS = ROOT.parent / 'cpu-sidecar-guard-20261217a'

def _kv(path):
    return {p[0].rstrip(':'): int(p[1]) for row in Path(path).read_text().splitlines()
            if len(p := row.split()) >= 2}

def snapshot():
    mem, vm = _kv('/proc/meminfo'), _kv('/proc/vmstat')
    psi = {row.split()[0]: float(row.split()[1].split('=')[1])
           for row in Path('/proc/pressure/memory').read_text().splitlines()}
    missing = {'memory': 0, 'swap': 0}
    # Reserve all sidecar promise tails conservatively. Stale/nonactive
    # reservations stop counting according to the sidecar's 120-second rule.
    units = json.loads((SIDECARS/'state.json').read_text())['units']
    user_cgroup = Path('/sys/fs/cgroup') / ('user.slice/user-%d.slice/user@%d.service/app.slice' % (os.getuid(), os.getuid()))
    for unit, p in units.items():
        if Path(unit).name != unit or not unit.endswith('.service'):
            raise ValueError('Bad sidecar unit identity')
        cg = user_cgroup/unit
        try:
            cur = int((cg/'memory.current').read_text())
            sw = int((cg/'memory.swap.current').read_text())
        except FileNotFoundError:
            if time.time() - p['reserved_at'] >= 120:
                continue
            cur = sw = 0
        missing['memory'] += max(0, p['memory_ceiling']-cur)
        missing['swap'] += max(0, p['swap_ceiling']-sw)
    return dict(t=time.monotonic(), available=mem['MemAvailable']*1024,
                swap_free=mem['SwapFree']*1024, swap_total=mem['SwapTotal']*1024,
                some=psi['some'], full=psi['full'], pswpin=vm['pswpin'],pswpout=vm['pswpout'],
                sidecar_memory_tail=missing['memory'],sidecar_swap_tail=missing['swap'])

def rates(a, b):
    dt=b['t']-a['t']
    if dt<=0: raise ValueError('Non-ascending pressure sample')
    return [max(0,b[k]-a[k])*os.sysconf('SC_PAGESIZE')/dt/M for k in ('pswpin','pswpout')]

def thrash(pair):
    i,o=pair
    return i>=12 or i>=4 and o>=12 or o>=24

def plan(s, *, memory_limit, swap_limit, minimum_memory, minimum_available=6*G,
         max_some=1.0, requested_swap=G):
    """Respect caller's approved caps; opt-in swap_limit is mandatory."""
    if not 0<minimum_memory<=memory_limit<=MAX_MEMORY or not 0<=swap_limit<=MAX_SWAP or not 0<=requested_swap<=MAX_SWAP:
        raise ValueError('Outside explicit per-task memory envelope')
    if s['some']>min(max_some,1.0) or s['full']>=1.0 or s['available']<max(minimum_available,FLOOR):
        return None
    headroom=s['available']-s['sidecar_memory_tail']-FLOOR
    mx=min(memory_limit,headroom//M*M)
    if mx<minimum_memory:
        return None
    sw=max(0,min(requested_swap,swap_limit,s['swap_total'],s['swap_free']-SWAP_RESERVE-s['sidecar_swap_tail'],
                 MAX_SWAP-s['sidecar_swap_tail']))//M*M
    # Normal throttle point leaves room to absorb a transient active working set.
    return dict(memory_max=mx,memory_high=max(minimum_memory,mx-G),swap_max=sw)

def await_low_pressure(*, check, receipt, timeout=60, **limits):
    """Call before dispatch/lock. Timeout is wall-accounted by caller's check."""
    deadline=time.monotonic()+timeout
    stable=0; previous=None
    while time.monotonic()<deadline:
        check()
        s=snapshot(); rate=rates(previous,s) if previous else None
        p=plan(s,**limits)
        stable=stable+1 if p and rate is not None and not thrash(rate) else 0
        receipt(dict(event='startup_sample', sample=s, rates_mib_s=rate, envelope=p, stable=stable))
        if stable>=3:
            return p
        previous=s; time.sleep(min(3,max(0,deadline-time.monotonic())))
    receipt(dict(event='ENGINEERING_STOP_HOST_START_PRESSURE'))
    raise HostPressure('Memory/PSI did not return to startup limits within bounded wait')

@contextlib.contextmanager
def one_recovery_lease():
    """Take in dispatcher and hold through systemd-run --wait. Fail closed, no new scheduler."""
    with (ROOT/'active.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise HostPressure('Another adaptive recovery owns the admission lease')
        yield

def property_args(p):
    return [f'MemoryAccounting=yes', f'MemoryHigh={p["memory_high"]}',
            f'MemoryMax={p["memory_max"]}',f'MemorySwapMax={p["swap_max"]}']

class HostPressure(RuntimeError):
    """A host resource protection stop, not a CUDA OOM."""

class RuntimeGuard:
    """Integrate with existing safe-poll boundary; don't wrap or retry the trainer."""
    def __init__(self, receipt, interval=5):
        self.last=None;self.bad=0;self.receipt=receipt;self.interval=interval
    def check(self):
        if self.last is not None and time.monotonic()-self.last['t']<self.interval:return
        s=snapshot()
        rate=rates(self.last,s) if self.last else [0,0]
        self.last=s
        self.bad=self.bad+1 if s['available']<FLOOR or s['full']>=1 or thrash(rate) else 0
        if self.bad or s['available']<EMERGENCY:
            self.receipt(dict(event='host_pressure',bad_samples=self.bad,sample=s,rates_mib_s=rate))
        if s['available']<EMERGENCY or self.bad>=4:
            self.receipt(dict(event='ENGINEERING_STOP_HOST_RUNTIME_PRESSURE'))
            raise HostPressure('Emergency memory floor or sustained PSI/paging')
