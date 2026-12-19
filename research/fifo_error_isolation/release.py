"""Linux stdlib: verify launcher process group, adopted children, extra services, and GPU."""
import os
import hashlib
from pathlib import Path
import subprocess
import time

ENV=b'MMD_QUEUE_RUN_TOKEN='
def command(*a):
    return subprocess.run(a,check=True,capture_output=True,text=True,timeout=5).stdout

def populated(path):
    if not path:return False
    p=Path('/sys/fs/cgroup')/path.lstrip('/')/'cgroup.events'
    try:x=p.read_text()
    except FileNotFoundError:return False # cgroup removed by systemd
    if 'populated 1' in x.splitlines():return True
    if 'populated 0' in x.splitlines():return False
    raise ValueError('unknown cgroup events')

def units():
    out=command('systemctl','--user','list-units','--type=service','--state=active,activating,deactivating',
                '--no-legend','--plain','--no-pager')
    names=[l.split()[0] for l in out.splitlines() if l.strip()]
    if not names:return {}
    text=command('systemctl','--user','show','--no-pager','--property=Id,InvocationID,ControlGroup,MainPID,ControlPID',*names)
    data={}
    for item in text.strip().split('\n\n'):
        d=dict(s.split('=',1) for s in item.splitlines() if '=' in s)
        if 'Id' not in d:raise ValueError('unverified active service inventory')
        if not d.keys()>={'InvocationID','ControlGroup','MainPID','ControlPID'}:raise ValueError('missing service proof fields')
        if populated(d['ControlGroup']) or int(d['MainPID']) or int(d['ControlPID']):
            data[d['Id']]=[d['InvocationID'],d['ControlGroup'],d['MainPID'],d['ControlPID']]
    return data

def gpu_snapshot():
    devices=command('nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits')
    check={}
    for line in devices.splitlines():
        if not line.strip():continue
        name,v=[x.strip() for x in line.split(',')]
        if not name.startswith('GPU-') or name in check:raise ValueError('unexpected GPU identity')
        check[name]=int(v)
    if not check:raise ValueError('GPU inventory empty')
    raw=command('nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits')
    pids=[]
    for line in raw.splitlines():
        if not line.strip() or line.strip()=='No running processes found':continue
        ident,p=[z.strip() for z in line.split(',')]
        if ident not in check:raise ValueError('unknown GPU in process query')
        pids.append([ident,int(p)])
    return {'devices_mib':check,'compute_apps':pids}

def before(gpu):
    g=gpu_snapshot()
    if gpu and g['compute_apps']:raise ValueError('GPU lock held, but pre-existing CUDA compute processes still present')
    return {'active_services':units(),'gpu':g,'gpu_task':bool(gpu)}

def worker_children(token):
    if not token:return []
    tag=ENV+token.encode();found=[];u=os.getuid()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=u:continue
            if tag in (p/'environ').read_bytes().split(b'\x00'):found.append(int(p.name))
        except FileNotFoundError:continue
        except PermissionError:
            # Other UIDs and unrelated setuid processes are not inherited
            # queue workers. A same-group process is separately fenced.
            continue
        except ProcessLookupError:continue
    return sorted(found)

def safe_declared_cpu_tail(n,v,proof):
    """Only the sealed L score sidecar counts; GPU and unknown changes still block."""
    if not proof or n not in proof.get('units',[]):return False
    try:
        code=Path(proof['entry'])
        if hashlib.sha256(code.read_bytes()).hexdigest()!=proof['sha256']:return False
        if not v[1] or int(v[2])<=0:return False
        cg=Path('/sys/fs/cgroup')/v[1].lstrip('/')
        rel=cg/'cgroup.procs'
        if int((cg/'memory.max').read_text())>5*(1<<30) or int((cg/'memory.swap.max').read_text())!=0:return False
        limit,period=(cg/'cpu.max').read_text().split()
        if limit=='max' or int(limit)>int(period):return False
        p=Path('/proc')/v[2]
        if os.fsencode(code) not in (p/'cmdline').read_bytes().split(b'\x00'):return False
        lock=Path(proof['gpu_lock']).resolve()
        for k in rel.read_text().split():
            proc=Path('/proc')/k
            if b'CUDA_VISIBLE_DEVICES=' not in (proc/'environ').read_bytes().split(b'\x00'):return False
            if any(os.readlink(f)==str(lock) for f in (proc/'fd').iterdir()):return False
        return True
    except (ValueError,OSError,KeyError,IndexError):return False

def after(s,pgid,token):
    if not s:return {'safe':False,'error':'no pre-dispatch proof (legacy or system-level)'}
    if pgid:
        try: os.killpg(int(pgid),0)
        except ProcessLookupError:pass
        else:return {'safe':False,'error':'stage process group still exists','pgid':pgid}
    orphan=worker_children(token)
    if orphan:return {'safe':False,'orphan_pids':orphan}
    present=units();diff={n:v for n,v in present.items() if s['active_services'].get(n)!=v}
    known={n:v for n,v in diff.items() if safe_declared_cpu_tail(n,v,s.get('protected_cpu_tail'))}
    unknown={n:v for n,v in diff.items() if n not in known}
    now=gpu_snapshot()
    # New detached user services that may own task resources are never
    # cleared with launcher status alone. A GPU task must return the device
    # to its idle envelope, including non-CUDA-driver accounting noise.
    base=s['gpu'];in_gpu=s['gpu_task']
    same=now['devices_mib'].keys()==base['devices_mib'].keys()
    gpu_ok=(same and (not now['compute_apps'] if in_gpu else
                       all(p in base['compute_apps'] for p in now['compute_apps'])))
    if in_gpu and same:
        gpu_ok &= all(v<=base['devices_mib'][d]+160 for d,v in now['devices_mib'].items())
    return {'safe':not unknown and bool(gpu_ok),'new_or_changed_populated_services':unknown,'proved_cuda_hidden_cpu_tails':known,'gpu':now}

def probe(s,pgid,token,tries=4):
    for q in range(tries):
        try:r=after(s,pgid,token)
        except (OSError,ValueError,subprocess.SubprocessError) as e:r={'safe':False,'error':repr(e)}
        if r['safe']:return r
        if q+1<tries:time.sleep(.5)
    return r
