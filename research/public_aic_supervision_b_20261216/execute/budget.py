"""Common cumulative hard caps; no phase-level budget reset."""
import os
import stat
import time
from pathlib import Path

CAPS=dict(gpu_lock_seconds=360, cpu_core_seconds=720, wall_seconds=600,
          memory_bytes=7<<30, reserved_bytes=4<<30, disk_bytes=int(1.5*(1<<30)))
# First two systemd outer clocks plus the single-image mechanism diagnosis.
# Disk charges both earlier cgroups and a conservative 64 KiB diagnostic allowance.
# Charge the pre-service guard attempt conservatively: 0.06 s each core/wall,
# and 512 KiB for its deployed source and receipts (no training cgroup existed).
PAST=dict(gpu_lock_seconds=0.,cpu_core_seconds=29.735,wall_seconds=33.087,
          disk_bytes=1044480,memory_peak_bytes=1423937536)
GUARD_STOP_ID='p-hard-20261216a-unified-resume'
GUARD_STOP_SHA='f2a71578e65640589f32c6446840042ed7bbe7d285e3855047653e1074759929'

RESUME_ID='p-hard-20261216a-pickle-resume'
RESUME_SHA='6368fca75856e29b530384ffb5fbfdf5081c0b203dbcabf6402a58f9975327b2'
RESUME_SERVICE_SHA='8da2734466131700b0a02e19298e1ccbe28ccafbce6e90d071d46dc577ecc27f'
DIAG_SHA='229b37af348988840d9addb551dbfaae8116352e29e028f0161d1249dcc0716f'
UNIFIED_AMENDMENT='bdbee9170a638f7266a031392b5f0428fbf59fc5'
FIRST_ID='p-hard-20261216a'
FIRST_SHA='5fb5faad3ac9dca80272fb12a2e52e8da851b1ad25dec9dda519cd62ae65bdcf'
FIRST_SERVICE_SHA='b86b3b89d3a5229f6a009faff8ff4898ff01e82d757bdefc567ac4da1d37b7d6'
FIRST_CAUSE="ModuleNotFoundError: No module named 'numpy._core.numeric'"

def group():
    return Path('/sys/fs/cgroup')/next(
        line[3:].lstrip('/') for line in Path('/proc/self/cgroup').read_text().splitlines()
        if line.startswith('0::'))

def cpu():
    return int(dict(line.split() for line in (group()/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6

def new_bytes(path):
    used=0
    for p in path.rglob('*'):
        try:
            f=p.lstat()
        except FileNotFoundError:
            # A checkpoint or receipt was renamed atomically; next poll sees it.
            continue
        if stat.S_ISREG(f.st_mode):
            used+=max(f.st_size,f.st_blocks*512)
    return used

def forecast(est,deadline,peak,job,needed_cpu,downstream_cpu,downstream_wall,extra_disk):
    left=deadline-time.monotonic()
    cpu_left=CAPS['cpu_core_seconds']-(cpu()-float(os.environ['PH_CPU_ZERO']))
    all_left=float(os.environ['PH_WALL_DEADLINE'])-time.monotonic()
    disk=new_bytes(job)+PAST['disk_bytes']
    return dict(passed=(est<left and needed_cpu+downstream_cpu<cpu_left and
                        est+downstream_wall<all_left and peak<=CAPS['reserved_bytes'] and
                        disk+extra_disk<CAPS['disk_bytes']),
                projected_remaining_seconds=est,remaining_seconds=left,
                cpu_left=cpu_left,projected_remaining_core_seconds=needed_cpu+downstream_cpu,
                remaining_service_wall_seconds=all_left,downstream_wall_reserve_seconds=downstream_wall,
                reserved=peak,disk_used_bytes=disk,additional_disk_reserve_bytes=extra_disk)

def forecast_train(est,deadline,peak,job,first_cpu):
    remaining_cpu=(cpu()-first_cpu)*680/19*1.2+20
    return forecast(est,deadline,peak,job,remaining_cpu,140,120,int(1.10*(1<<30)))

def forecast_export(est,deadline,peak,job,cpu8):
    remaining_cpu=(cpu()-cpu8)*668/24*1.2+10
    return forecast(est,deadline,peak,job,remaining_cpu,45,60,int(.42*(1<<30)))
