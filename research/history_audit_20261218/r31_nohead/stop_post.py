"""Failure-only systemd fallback. Never promotes preserved result fragments."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def publish(d,env,cg):
    p=d/'terminal.json'
    if p.exists():
        return False  # preserved producer terminal wins
    inv=env.get('INVOCATION_ID')
    claim=d/'claimed'
    if not inv or (claim.exists() and claim.read_text().strip()!=inv):
        raise ValueError('stop-post outside the single bound systemd invocation')
    z=json.loads((d/'deployment.json').read_bytes())
    result=d/'result/complete.json'
    # Complete payload by itself is not a successful service exit or release.
    status=env.get('SERVICE_RESULT','unavailable')
    typ=env.get('EXIT_CODE')
    raw=env.get('EXIT_STATUS')
    limits=status in ('timeout','oom-kill','resources') or raw in ('XCPU','XFSZ')
    metric=lambda key:int((cg/key).read_text()) if (cg/key).is_file() else None
    try:
        used=int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6+8.
        mem=metric('memory.peak')
        swap=metric('memory.swap.peak')
    except (OSError,ValueError,KeyError):
        used=mem=swap=None
    q=dict(outcome='RESOURCE_STOP' if limits else 'ENGINEERING_STOP',exit_code=70 if limits else 1,
           source=z['source'],approval=z['approval'],invocation_id=inv,recorded_at=time.time(),
           result_sha256=None,unverified_fragment_sha256=sha(result) if result.is_file() else None,
           systemd_service_result=status,systemd_exit_code=typ,systemd_exit_status=raw,
           cpu_core_s=used,memory_peak_bytes=mem,swap_peak_bytes=swap,gpu_s=0,
           accounting_complete=False,requires_external_release_proof=True)
    t=d/('.terminal.stop-'+uuid.uuid4().hex+'.part')
    try:
        with t.open('x') as f:
            json.dump(q,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        try:os.link(t,p)
        except FileExistsError:return False
        fs=os.open(d,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fs)
        finally:os.close(fs)
    finally:t.unlink(missing_ok=True)
    return True


if __name__=='__main__':
    cg=next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    publish(Path(sys.argv[1]),os.environ,Path('/sys/fs/cgroup')/cg.lstrip('/'))
