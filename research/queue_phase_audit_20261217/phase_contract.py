"""One-job phase journal. Serial GPU worker remains the only GPU dispatcher."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import time
from contextlib import contextmanager
from pathlib import Path

TERMINAL = {'COMPLETE', 'PARTIAL', 'FAILED', 'DEPENDENCY_UNMET'}
WAITING = {'GPU_PENDING', 'GPU_RUNNING', 'CPU_PENDING', 'CPU_RUNNING'}
FIELDS = ('cpu_ns', 'gpu_ns', 'wall_ns', 'disk_bytes')
ORIGINS = {'gpu', 'cpu'}

def atomic(path, body):
    tmp = path.with_name('.'+path.name+f'.{os.getpid()}.tmp')
    with tmp.open('x') as f:
        json.dump(body, f, separators=(',',':'), sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def require(ok,why):
    if not ok:raise ValueError(why)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def manifest_file(root,rel):
    relative=Path(rel)
    require(str(relative)==rel and not relative.is_absolute() and '..' not in relative.parts,'invalid asset path')
    p=root/relative
    require(p.resolve()==p and p.is_file() and not p.is_symlink(),'asset missing, symlink, or outside run')
    s=p.stat()
    h=sha(p)
    after=p.stat()
    require(stat.S_ISREG(s.st_mode) and s.st_size>0 and file_stamp(s)==file_stamp(after),'unsealed writing')
    return {'path':rel,'sha256':h,'bytes':s.st_size}

def file_stamp(s):
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def mono():
    return time.monotonic_ns()

def boot_id():
    p=Path('/proc/sys/kernel/random/boot_id')
    return p.read_text().strip() if p.exists() else 'synthetic-local-boot'


class Journal:
    def __init__(self,root,job,plan_sha,caps,gpu_roles,cpu_roles):
        self.root=Path(root).resolve()
        self.j=self.root/'phase-state.json'
        self.lock=self.root/'phase-state.lock'
        self.job=job;self.plan_sha=plan_sha;self.caps=caps
        self.roles={'gpu':set(gpu_roles),'cpu':set(cpu_roles)}
        require(set(caps)==set(FIELDS) and all(type(v)==int and v>0 for v in caps.values()),'caps')

    @contextmanager
    def guard(self):
        with self.lock.open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            s=self.read() if self.j.exists() else self.new()
            yield s

    def new(self):
        return {'job':self.job,'plan_sha':self.plan_sha,'status':'GPU_PENDING','started_ns':None,'boot_id':boot_id(),
                'caps':self.caps,'resources':dict.fromkeys(FIELDS,0),'claims':{},'assets':{},'events':[]}

    def read(self):
        d=json.loads(self.j.read_text())
        require((d['job'],d['plan_sha'],d['caps'])==(self.job,self.plan_sha,self.caps),'plan drift')
        require(d.get('boot_id')==boot_id(),'boot changed: monotonic resume prohibited')
        return d

    def update(self,s,st,event,extra=None):
        require(st in WAITING|TERMINAL,'unknown state')
        s['status']=st
        s['events'].append({'phase':st,'event':event,'at_ns':mono(),**(extra or {})})
        atomic(self.j,s)

    def prepare(self,start_ns):
        with self.guard() as s:
            require(s['status']=='GPU_PENDING' and not s['claims'] and s['started_ns'] is None
                    and type(start_ns) is int and 0<start_ns<=mono(),'invalid new dispatch clock')
            s['started_ns']=start_ns
            self.update(s,'GPU_PENDING','original dispatch clock attested')
            return s

    def claim(self,kind,unit,invocation):
        require(kind in ORIGINS and unit and invocation,'claim ownership missing')
        with self.guard() as s:
            if kind in s['claims']:
                prior=s['claims'][kind]
                require(prior=={'unit':unit,'invocation':invocation},'execution already claimed by a different invocation')
                return False   # reattach/log only; never redo this phase
            require(s['status']==kind.upper()+'_PENDING','not pending')
            if kind=='gpu':
                if s['started_ns'] is None:s['started_ns']=mono()
            self.time_left(s)
            s['claims'][kind]={'unit':unit,'invocation':invocation}
            self.update(s,kind.upper()+'_RUNNING','claimed',s['claims'][kind])
            return True

    def time_left(self,s=None):
        s=s or self.read()
        require(s['started_ns'] is not None,'not started')
        v=self.caps['wall_ns']-(mono()-s['started_ns'])
        require(v>0,'shared absolute wall cap')
        return v

    def _attest(self,s,kind,unit,inv,asset_paths,cost,cuda_exited,verified=None):
        require(s['status']==kind.upper()+'_RUNNING' and
                s['claims'].get(kind)=={'unit':unit,'invocation':inv},'wrong phase owner')
        require(set(cost)==set(FIELDS) and all(type(v)==int and v>=0 for v in cost.values()),'invalid resource data')
        require(cuda_exited,'CUDA producer still may be live')
        require(kind!='cpu' or cost['gpu_ns']==0,'CPU phase cannot claim GPU')
        self.time_left(s)
        merged=dict(s['resources'])
        for f,v in cost.items():
            if f in ('cpu_ns','gpu_ns'): merged[f]+=v
            elif f=='wall_ns':
                require(v<=self.caps[f],'reported wall exceeds cap')
                merged[f]=max(merged[f],v,mono()-s['started_ns'])
            else:
                require(v>=merged[f],'disk receipt is nonmonotonic')
                merged[f]=v
            require(merged[f]<=self.caps[f],'cumulative '+f)
        require(set(asset_paths)<=self.roles[kind] and not set(asset_paths)&set(s['assets']),
                'unexpected or duplicate role')
        for role,path in asset_paths.items():
            v=verified[role] if verified is not None else manifest_file(self.root,path)
            require(v['path']==path,'unexpected pre-seal path')
            if verified is not None:
                require(list(file_stamp((self.root/path).stat()))==v['_stamp'],'pre-sealed bytes changed')
                v={k:x for k,x in v.items() if k!='_stamp'}
            s['assets'][role]=v
        s['resources']=merged

    def gpu_ready(self,unit,inv,asset_paths,cost,cuda_exited,verified=None):
        with self.guard() as s:
            self._attest(s,'gpu',unit,inv,asset_paths,cost,cuda_exited,verified)
            require(set(asset_paths)==self.roles['gpu'],'required native assets incomplete')
            self.update(s,'CPU_PENDING','sealed GPU handoff')
            return s

    def terminal(self,kind,unit,inv,status,asset_paths,cost,cuda_exited,reason):
        require(status in TERMINAL,'not a terminal result')
        with self.guard() as s:
            self._attest(s,kind,unit,inv,asset_paths,cost,cuda_exited)
            if status=='COMPLETE':
                require(kind=='cpu' and set(asset_paths)==self.roles['cpu'],'required CPU assets incomplete')
            elif status=='PARTIAL':
                require(bool(s['assets']),'partial requires usable assets')
            else:
                require(not asset_paths,'failed or unmet must not publish new trusted assets')
            self.update(s,status,reason)
            return s

    def finish_after_exit(self,kind,status,reason,witness,identity=None,cost=None):
        # ExecStopPost or an explicit verified observer, after the producing process died.
        # This path cannot publish additional assets or reset/rerun a phase.
        require(witness and kind in ORIGINS and status in ('FAILED','DEPENDENCY_UNMET'),'no verified failure witness')
        with self.guard() as s:
            if s['status'] in TERMINAL:return s
            require(s['status'] in (kind.upper()+'_PENDING',kind.upper()+'_RUNNING'),'wrong phase terminalization')
            prior=s['claims'].get(kind)
            require(prior is None or identity==prior,'failure witness is not for original claim')
            unknown=cost is None
            if cost is not None:
                require(set(cost)==set(FIELDS) and all(type(v)==int and v>=0 for v in cost.values()),'bad partial cost')
                require(kind!='cpu' or cost['gpu_ns']==0,'CPU cost cannot contain GPU')
                m=s['resources']
                m['cpu_ns']+=cost['cpu_ns'];m['gpu_ns']+=cost['gpu_ns']
                m['wall_ns']=max(m['wall_ns'],cost['wall_ns'])
                m['disk_bytes']=max(m['disk_bytes'],cost['disk_bytes'])
            self.update(s,status,reason,{'resource_measurement_incomplete':unknown,
                         'over_budget':any(s['resources'][k]>self.caps[k] for k in FIELDS)})
            return s

    def fail_detached(self,why,witness,kind="cpu"):
        """Unknown/lost CPU unit: explicit fail without rerunning or claiming exact usage."""
        require(witness,'unit demonstrably gone')
        with self.guard() as s:
            require(kind in ORIGINS and s['status'] in (kind.upper()+'_PENDING',kind.upper()+'_RUNNING'),'not an interrupted owned phase')
            self.update(s,'FAILED',why,{'resource_measurement_incomplete':True})
            return s

    def verified_inputs(self,roles):
        s=self.read()
        for role in roles:
            v=s['assets'][role]; require(manifest_file(self.root,v['path'])==v,'handoff asset identity drift')
        return s

def dependency(root,producer,role,*,accepted_status):
    """Partials and current GPU handoffs are opt-in by role; default consumers require COMPLETE."""
    require(accepted_status and not (set(accepted_status)-{'COMPLETE','PARTIAL','CPU_PENDING','CPU_RUNNING'}),
            'unknown dependency policy')
    if producer['status'] not in accepted_status:return False
    a=producer['assets'].get(role)
    if not a:return False
    return manifest_file(Path(root).resolve(),a['path'])==a

def projection(transport,j):
    """Transport done says only the GPU stage landed a CPU handoff; never science success."""
    if j is None:
        return ('FAILED' if transport in ('failed','interrupted') else
                'DEPENDENCY_UNMET' if transport=='blocked' else 'GPU_PENDING' if transport=='queued' else 'UNVERIFIED')
    return j['status']
