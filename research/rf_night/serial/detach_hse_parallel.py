"""Pending-only release of the existing HSE row for separately approved one-shot CPU execution."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess as sp
import time
from fifo_gate import ROOT, P, AUNIT, IUNIT, read, write, sha, show
from hse_fifo import HSE, IRX, FULL, LEGACY, qroot, config

AUTH='Sentinel_91fd9b7f5ad88191b05847a495e88ffe'

def parse(s):
    out=set()
    for x in s.split(','):
        a=x.split('-')
        out.update(range(int(a[0]),int(a[-1])+1))
    return out

def siblings(i):
    return parse(Path('/sys/devices/system/cpu',f'cpu{i}/topology/thread_siblings_list').read_text().strip())

def detach(q,proof):
    rows=q['tasks'];ids=[t['spec']['id'] for t in rows]
    i,j,k=(ids.index(x) for x in (IRX,HSE,FULL))
    assert not q['paused'] and i<j<k
    assert rows[i]['status']=='running' and rows[i].get('pid',0)>0
    assert rows[j]['status']=='queued' and rows[j]['stage']==0 and not rows[j].get('resume')
    assert rows[k]['status']=='queued' and rows[k]['stage']==0
    assert sum(t['status']=='running' for t in rows)==1
    row=rows[j]
    assert row['spec']['authorized'] is True and row['spec']['gpu'] is False
    row.update(status='cancelled',parallel_dispatch=proof,boundary='Detached pending row only; no original FIFO retry')
    return row

def main():
    m=config()
    assert show(m['unit'])['LoadState']=='not-found'
    assert not (P/'hse.invoked').exists() and not (P/'hse.parallel-detached.json').exists()
    assert not Path(m['production_directory'],'delivery').exists()
    fence=P/'hse.parallel-admission.json';adm=read(fence)
    assert adm['approval']==AUTH and adm['passed'] is True
    assert all(adm[x] is True for x in ('io_safe','isolated','memory_safe','A_throughput_safe'))
    assert 0<=time.time()-adm['measured_unix']<180, 'Parallel safety evidence expired'
    cpu=adm['cpu'];assert type(cpu) is int
    actual=siblings(cpu);assert actual==set(adm['siblings'])
    a=show(AUNIT)
    assert a['ActiveState']=='active' and a['InvocationID']=='c4ad4c4462b8462b8f257be12c44f572'
    pa=os.sched_getaffinity(int(a['MainPID']))
    assert pa==set(adm['A_cpu_affinity']) and not actual&set.union(*(siblings(x) for x in pa))
    avail=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    assert avail>6*2**30, 'Headroom fell after admission'
    # Do not take or even query the GPU here. Existing RF A owns it throughout.
    # No stop/send-signal; only immutable metadata, topology and queue lock.
    spec=importlib.util.spec_from_file_location('legacy_fifo',LEGACY)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert Path(mod.DEFAULT)==qroot
    proof=dict(approval=AUTH,unit=m['unit'],cpu=cpu,siblings=sorted(actual),A_invocation=a['InvocationID'],
               safety_check_sha256=sha(fence),detached_unix=time.time())
    with mod.state(qroot) as q:
        result=detach(q,proof)
    write(P/'hse.parallel-detached.json',dict(queue=result,no_execution_started_by_detacher=True))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
