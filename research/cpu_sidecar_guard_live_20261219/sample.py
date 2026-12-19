"""Read-only real midpoint/interval receipts, no changes and no service."""
import json,os,re,subprocess,time
from pathlib import Path
base=Path.home()/'projects/mmd'
R=base/'runs/research/ecdet-x-context-paired-20261219a-r1'
G=base/'runs/ops/cpu-sidecar-guard-20261217a'
F=base/'runs/ops/training-queue/state.json'
U='mmd-ecdet-x-context-paired-20261219a-r1-gpu.service'
C=Path('/sys/fs/cgroup')

def run(*a):
    p=subprocess.run(a,text=True,capture_output=True,timeout=3,check=True)
    return p.stdout.strip()
def kv(p):
    return dict(l.split()[:2] for l in p.read_text().splitlines() if len(l.split())>=2)
def pressure(p):
    return {l[0]:dict((k,float(v) if k!='total' else int(v)) for z in l[1:] for k,v in [z.split('=')]) for l in [x.split() for x in p.read_text().splitlines()]}
def unit(u):
    return dict(x.split('=',1) for x in run('systemctl','--user','show',u,'-pMainPID','-pActiveState','-pControlGroup','-pInvocationID','-pCPUQuotaPerSecUSec','-pCPUQuotaPeriodUSec','-pAllowedCPUs').splitlines() if '=' in x)
pins=unit(U)
assert pins['ActiveState']=='active' and pins['MainPID']=='41256' and pins['InvocationID']=='ac72469ba4b941a8a69c4884d20a7036',pins
c=(C/pins['ControlGroup'].lstrip('/')).resolve();anc=[c,*list(c.parents)[:4]]
anc=[x for x in anc if x.is_relative_to(C) and (x/'cpu.stat').is_file()]
top={}
for p in sorted(Path('/sys/devices/system/cpu').glob('cpu[0-9]*')):
    t=p/'topology'
    top[p.name]={k:(t/k).read_text().strip() for k in ('thread_siblings_list','core_id','physical_package_id') if (t/k).is_file()}
def cg(g):
    return dict(path=str(g.relative_to(C)),cpu_stat=kv(g/'cpu.stat'),cpu_pressure=pressure(g/'cpu.pressure'),
       cpu_max=(g/'cpu.max').read_text().strip() if (g/'cpu.max').is_file() else 'root',
       cpuset=(g/'cpuset.cpus.effective').read_text().strip() if (g/'cpuset.cpus.effective').is_file() else '',
       mem_max=(g/'memory.max').read_text().strip() if (g/'memory.max').is_file() else 'root',
       mem_current=int((g/'memory.current').read_text()) if (g/'memory.current').is_file() else None)
def trainlog():
    p=next((R/'fifo').glob('*.stdout.log'));s=p.stat()
    with p.open('rb') as f:
        f.seek(max(0,s.st_size-32768));d=f.read().decode('utf-8','replace')
    # Reports newest steps, not a made-up per-step trace.
    rx=r'Epoch: \[(\d+)\]\s+\[\s*(\d+)/(\d+)\].*?time: ([0-9.]+)  data: ([0-9.]+)  max mem: (\d+)'
    return dict(last_revisions=[dict(epoch=int(e)+1,iter0=int(i),batch_count=int(n),logged_time_s=float(t),logged_data_s=float(a),max_memory_MiB=int(m)) for e,i,n,t,a,m in re.findall(rx,d)][-3:],
                mtime_ns=s.st_mtime_ns,prefix_context_seen=(R/'arms/CONTEXT/projected-budget-epoch-1.json').is_file(),
                e2_ordinary_sealed=(R/'arms/ORDINARY/epoch-2.json').is_file())
def get():
    start=time.monotonic_ns()
    stats={row[0]:list(map(int,row[1:])) for l in Path('/proc/stat').read_text().splitlines() if (row:=l.split()) and re.fullmatch(r'cpu[0-9]*',row[0])}
    mi={l.split()[0][:-1]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemAvailable:','SwapTotal:','SwapFree:'))}
    v={k:int(n) for k,n in kv(Path('/proc/vmstat')).items() if k in ('pswpin','pswpout')}
    z=dict(monotonic_ns=start,real_ns=time.time_ns(),proc_stat=stats,pressure={k:pressure(Path('/proc/pressure')/k) for k in ('cpu','io','memory')},
           mem_bytes=mi,vm=v,cgroups=[cg(g) for g in anc],training_log=trainlog(),
           original_reservations=json.loads((G/'state.json').read_text())['units'],
           gpu=run('nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw','--format=csv,noheader,nounits'),
           disk=(Path('/sys/class/block/sda/stat').read_text().strip() if Path('/sys/class/block/sda/stat').is_file() else None))
    z['sample_elapsed_ms']=(time.monotonic_ns()-start)/1e6
    return z
start=time.monotonic()
print(json.dumps(dict(header=True,unit=U,actual_unit=pins,topology=top,kernel_clk_tck=os.sysconf('SC_CLK_TCK'),
        sample_period_s=10,intervals=6,guard_control_sha=subprocess.check_output(['sha256sum',str(G/'control.py')],text=True).split()[0])),flush=True)
for i in range(7):
    time.sleep(max(0,start+10*i-time.monotonic()))
    print(json.dumps(get(),separators=(',',':')),flush=True)
p=unit(U);assert p['InvocationID']==pins['InvocationID'] and p['MainPID']==pins['MainPID'] and p['ActiveState']=='active',p
print(json.dumps(dict(end=True,train_identity_unchanged=p,elapsed_s=time.monotonic()-start)),flush=True)
