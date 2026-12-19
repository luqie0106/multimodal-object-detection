"""Opt-in Linux wrapper; no authority to queue, no CUDA, no score outside original scope."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import run
from contract import require

APPROVAL = 'Sentinel_0d3b186f76848191aa5f29bf16dc6549'
IDENTITY = 'PBJ_COND_B700_SINGLE_READ'
NEW_DISK = 50 * 1024 * 1024
MIB = 1024 * 1024


def fdstate():
    return Path('/sys/fs/cgroup') / next(
        x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines()
        if x.startswith('0::'))


def safe_write(path, val):
    tmp = path.with_suffix('.pending')
    with tmp.open('x') as f:
        json.dump(val, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,path)
    tmp.unlink()
    fd=os.open(path.parent,os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('deployment_sha')
    a=p.parse_args()
    started=time.monotonic()
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1
            and all(os.getenv(x)=='1' for x in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')),
            'CPU-only single-lane environment required')
    spec=a.out/'deployment.json'
    require(run.digest(spec)==a.deployment_sha,'independent pinned source required')
    s=run.read(spec)
    require(s['scope']==IDENTITY and s['approval']==APPROVAL and s['caps']==dict(cpu=180,wall=300,ram=2**31,
            disk=NEW_DISK,gpu=0,swap=0)
            and all(run.digest(a.out/k)==v for k,v in s['files'].items()), 'permit/source')
    require(os.environ.get('INVOCATION_ID') and fdstate().name==s['unit'] and
            (fdstate()/'memory.swap.max').read_text().strip()=='0' and
            int((fdstate()/'memory.max').read_text())<=s['caps']['ram'], 'actual scoped systemd limits')
    require(all(not (a.out/k).exists() for k in ('pilot.json','result.json','execution-receipt.json')), 'once')
    resource.setrlimit(resource.RLIMIT_CPU,(179,180))
    # Only the historical directory is ever read; frozen input bytes stay intact.
    bank=a.project/'runs/research/pbj-x0-20261217a'
    run.authenticate(bank,False)
    import numpy as np
    pil=time.monotonic()
    pcpu=time.process_time()
    geo=run.read(bank/'extract-geometry.json')
    ids=[j for g in geo[:32] for j in g['ids']]
    require(len(geo)==700 and ids==list(range(len(ids))) and bool(ids), 'first32 frozen ingest order')
    arr=np.load(bank/'vision.npy',mmap_mode='r',allow_pickle=False)
    require(arr.shape==(run.N,19,385) and arr.dtype==np.float16, 'original feature header')
    sample=np.asarray(arr[:len(ids)], np.float32)
    assert np.isfinite(sample).all()
    v=np.random.default_rng(2026121701).choice([-1.,1.],(384,16)).astype(np.float32)/np.sqrt(384)
    assert np.isfinite(sample[:,:,1:]@v).all()
    with (bank/'vision.npy').open('rb') as f:
        payload=f.read(len(ids)*19*385*2)
    require(len(payload)==len(ids)*19*385*2, 'pilot raw bank ingress')
    hashlib.sha256(payload).hexdigest()
    seconds=time.monotonic()-pil
    cpu_s=time.process_time()-pcpu
    projected_wall=1.2*(time.monotonic()-started+run.N/len(ids)*seconds+65)
    projected_cpu=1.2*(time.process_time()+run.N/len(ids)*cpu_s+65)
    safe_write(a.out/'pilot.json',dict(images=32,rows=len(ids),measured_wall=seconds,
        measured_cpu=cpu_s,projected_whole_wall=projected_wall,projected_whole_cpu=projected_cpu,
        zero_gpu=True,first32_no_labels=True,pass_gate=projected_wall<=300 and projected_cpu<=174))
    del arr,sample,payload
    require(projected_wall<=300 and projected_cpu<=174,'original budget projection failed')
    sys.argv=['run.py','--bank',str(bank),'--project',str(a.project),'--out',str(a.out/'result.json'),
              '--execution-authority',APPROVAL]
    run.main()
    cpu_s=time.process_time()
    elapsed=time.monotonic()-started
    mem=int((fdstate()/'memory.peak').read_text())
    swap=int((fdstate()/'memory.swap.peak').read_text())
    amount=sum(k.stat().st_size for k in a.out.iterdir() if k.is_file())
    require(cpu_s<=180 and elapsed<=300 and mem<=2**31 and swap==0 and amount<=NEW_DISK,
            'actual consumption prevents accepted completion')
    safe_write(a.out/'execution-receipt.json',dict(status='COMPLETE',invocation=os.environ['INVOCATION_ID'],
        elapsed_s=elapsed,cpu_s=cpu_s,memory_peak=mem,swap_peak=swap,new_disk_bytes=amount,gpu=False,
        result_sha256=run.digest(a.out/'result.json'),pilot_sha256=run.digest(a.out/'pilot.json'),
        deployment_sha=a.deployment_sha))
if __name__=='__main__':
    main()
