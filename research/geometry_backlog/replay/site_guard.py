"""Owner-approved opt-in for two small studies under B's own one-core quota."""
import importlib.util
from pathlib import Path
import json,os,subprocess,sys,time
G=1<<30
ROOT=Path.home()/'projects/mmd'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
WATCH='mmd-cpu-sidecar-guard-20261217a.service'
B='mmd-astra-codetr-b50-e20-fit.service'
BP=ROOT/'runs/research/astra-codetr-swinb-b50-continue-20261218a/block-20/fit/progress.json'
MEM=2560*1024**2
ALLOW={f'mmd-clean1400-{k}-geometry-backlog-20261218a.service' for k in ('r20','r16')}

def original():
    spec=importlib.util.spec_from_file_location('mmd_existing_guard',GUARD/'control.py')
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);return v

def cpu_topology():
    base=Path('/sys/devices/system/cpu')
    ids=(base/'cpu6/topology/thread_siblings_list').read_text().strip()
    if ids!='6,14':raise ValueError('physical core/sibling topology differs')
    online=(base/'online').read_text().strip()
    if online!='0-15':raise ValueError('unexpected online CPU distribution')
    return ids

def read_b(old):
    props=old.props(B);name=props['ControlGroup']
    if props['ActiveState']!='active' or not name.endswith('/'+B):raise ValueError('named protected B fit not live')
    group=Path('/sys/fs/cgroup')/name.lstrip('/')
    root=Path('/sys/fs/cgroup')
    q={str(group): (group/'cpu.max').read_text().strip()}
    if q[str(group)]!='100000 100000':raise ValueError('B no longer has separately measured 1-core quota')
    for p in group.parents:
        if p==root:
            if (p/'cpu.max').exists() and (p/'cpu.max').read_text().split()[0]!='max':raise ValueError('root CPU limit')
            q[str(p)]=(p/'cpu.max').read_text().strip() if (p/'cpu.max').exists() else 'root:no controller cap'
            break
        rel=p/'cpu.max'
        if not rel.is_file() or rel.read_text().split()[0]!='max':raise ValueError('shared ancestor CPU limit')
        q[str(p)]=rel.read_text().strip()
    # This user slice does not delegate cpuset. Check actual live scheduling
    # affinity instead of requiring a controller file that cannot exist here.
    leader=int(props['MainPID'])
    if leader<=0 or os.sched_getaffinity(leader)!=set(range(16)):raise ValueError('B leader live CPU layout changed')
    for pid in (group/'cgroup.procs').read_text().split():
        try: live_mask=os.sched_getaffinity(int(pid))
        except ProcessLookupError: continue
        if not live_mask or not live_mask<=set(range(16)):raise ValueError('B child affinity cannot be established')
    z=old.cgroup(props);p=json.loads(BP.read_bytes())
    if (z['swap']!=0 or props['MemorySwapMax']!='0' or int(props['MemoryMax'])!=9*G or
        z['memory']>=int(props['MemoryHigh'])):raise ValueError('B memory/swap protection')
    return group,z,q,p

def stats():
    return {row.split()[0]:[int(v) for v in row.split()[1:9]] for row in
        Path('/proc/stat').read_text().splitlines() if row.split()[0] in ('cpu','cpu6','cpu14')}

def shares(a,b):
    out={}
    for k,v in b.items():
        d=[x-y for x,y in zip(v,a[k])]
        out[k]=100*(1-(d[3]+d[4])/sum(d))
    return out

def short_sample(old,group):
    p=stats();bc=old.kv(group/'cpu.stat');t=time.monotonic();obs=[]
    for _ in range(3):
        time.sleep(2); pn=stats();bn=old.kv(group/'cpu.stat');tn=time.monotonic()
        use=shares(p,pn);use['B_running_cores']=(bn['usage_usec']-bc['usage_usec'])/(tn-t)/1e6
        use['B_throttled_periods']=bn['nr_throttled']-bc['nr_throttled'];obs.append(use)
        p,bc,t=pn,bn,tn
    if any(o['cpu']>25 or max(o['cpu6'],o['cpu14'])>15 or o['cpu6']+o['cpu14']>20 for o in obs):
        raise ValueError('candidate core/sibling or system busy in live samples')
    if sum(o['B_throttled_periods'] for o in obs)<1 or min(o['B_running_cores'] for o in obs)<.75:
        raise ValueError('high-PSI explanation not seen in leaf quota samples')
    return obs

def ensure_watcher(old):
    state=old.props(WATCH)
    if state['ActiveState']=='active':return
    if state['ActiveState'] not in ('inactive','failed') or int(state['MainPID'])!=0:
        raise ValueError('original watcher is not restartable cleanly')
    argv=old.command('systemctl','--user','show',WATCH,'-p','ExecStart','--value')
    if f'/usr/bin/python3 -Bu {GUARD}/control.py watch' not in argv:
        raise ValueError('unknown original watcher definition')
    old.command('systemctl','--user','start',WATCH)
    if old.props(WATCH)['ActiveState']!='active':raise RuntimeError('original watcher not rearmed')

def reserve(unit,old):
    if unit not in ALLOW:raise ValueError('unit not explicitly allowed')
    siblings=cpu_topology();group,_,q,_=read_b(old)
    samples=short_sample(old,group)
    with old.locked():
        state=old.load();x=old.snapshot(state);now=time.time()
        gr,b,curq,p=read_b(old)
        if gr!=group or q!=curq:raise ValueError('B changed during live sample')
        before=0;sw=0;distinct={}
        for n,z in list(state['units'].items()):
            j=x['jobs'][n]
            if not old.live(j) and j['ActiveState']!='activating' and now-z['reserved_at']>=120:
                del state['units'][n];continue
            if n==unit or set(z['cpus'])&{6,14}:raise ValueError('active reservation on candidate CPU/core')
            if old.live(j) and not j.get('cuda_hidden'):raise ValueError('peer CUDA state unavailable')
            cg=j.get('ControlGroup') or n
            if cg==b['ControlGroup']:continue  # counted exactly once below, actual leaf
            if cg in distinct:raise ValueError('multiple owners claim same cgroup')
            distinct[cg]=n
            before+=max(0,z['memory_ceiling']-j.get('memory',0))
            sw+=max(0,z['swap_ceiling']-j.get('swap',0))
        tail=max(0,int(b['MemoryMax'])-b['memory'])
        projected=x['available']-tail-before-MEM
        if (projected<3*G or x['swap_free']-sw<2*G or sw>2*G or
            x['memory_psi']['some']>=1 or x['io_psi']['full']>=1 or x['cpu_psi']['full']>0):
            raise ValueError(f'pressure or projected memory unsafe, bytes={projected}')
        free=old.command('systemctl','--user','list-units','--type=service','--state=activating,running','--no-legend','--plain')
        if any(any(k in line for k in ('mmd-production','realhs','-medoid-','-deim-import-','-owl-v0-')) for line in free.splitlines()):
            raise ValueError('active production or heavy peer; opt-in does not preempt')
        ensure_watcher(old)
        state['units'][unit]=dict(memory_ceiling=MEM,swap_ceiling=0,priority=4,cpus=[6],reserved_at=time.time())
        old.atomic(GUARD/'state.json',state)
    return dict(unit=unit,node_cpu=6,siblings=siblings,sampled_shares=samples,global_psi=x['cpu_psi'],ancestry=q,
       available=x['available'],protected_B_unused_max=tail,other_reserved_unused=before,projected_available=projected,
       B_progress=p,B_group=str(group),watcher=WATCH)

def supervise(d,child):
    """Same service and shared lock. Only terminate own CPU scorer on regressions."""
    old=original();base=json.loads((d/'admitted.json').read_bytes())
    log=d/'guard.jsonl';hist=[base['B_progress']];seen=hist[0]['update'];bad=0;last=None
    reason=None
    while child.poll() is None:
        try:
            cg,b,_,p=read_b(old)
            if str(cg)!=base['B_group']:raise ValueError('protected B cgroup changed')
            mi=old.kv('/proc/meminfo');mp=old.psi('/proc/pressure/memory');io=old.psi('/proc/pressure/io')
            bp=old.psi(cg/'cpu.pressure')
            tick=p['update']!=seen
            if tick:hist.append(p);seen=p['update']
            elapsed=time.time()-BP.stat().st_mtime
            ref=base['B_progress']['epoch_step_seconds']
            same=[v for v in hist[:-1] if v['epoch']==p['epoch'] and p['update']-v['update']>=150
                 and 40<=(v['update']-1)%700<=560 and 0<(p['update']-1)%700<=675]
            comp=same[-1] if same else None
            recent=((p['wall_seconds']-comp['wall_seconds'])/(p['update']-comp['update'])) if comp else None
            if tick and len(hist)>1 and p['epoch']==hist[-2]['epoch'] and 40<(p['update']-1)%700<=675:
                h=hist[-2];last=(p['wall_seconds']-h['wall_seconds'])/(p['update']-h['update'])
                bad=bad+1 if last>1.18*ref else 0
            if tick and p['epoch']!=hist[-2]['epoch']:bad=0
            with log.open('a') as f:
                f.write(json.dumps(dict(time=time.time(),B=p,memory_available=mi['MemAvailable']*1024,
                     memory_some=mp['some'],io_full=io['full'],B_cpu_psi=bp,short_s_step=last,
                     recent_same_epoch_150_up_s_step=recent,exact_recent_steps=(p['update']-comp['update']) if comp else 0,
                     reference_rolling_s_step=ref))+'\n')
            if mi['MemAvailable']*1024<3*G or mp['some']>=1 or io['full']>=4:
                reason='host memory/I/O pressure guard';break
            if bad>=3 or recent is not None and recent>1.12*ref:
                reason='protected B sustained comparable-step slowdown';break
            if elapsed>45 and 50<(p['update']-1)%700<625:
                reason='protected B progress stalled away from epoch boundaries';break
        except (OSError,KeyError,ValueError,subprocess.SubprocessError) as e:
            reason='runtime guard unavailable: '+str(e);break
        time.sleep(4)
    if reason:
        old.atomic(d/'guard-stop.json',dict(outcome='RESOURCE_STOP',reason=reason,only='own CPU process'))
        child.terminate()
        try:child.wait(timeout=3)
        except subprocess.TimeoutExpired:child.kill();child.wait()
        return 75
    return child.wait()

if __name__=='__main__':
    d=Path(sys.argv[1]);arm=sys.argv[2]
    if arm not in ('r20','r16') or d!=ROOT/'runs/research'/f'clean1400-{arm}-geometry-backlog-20261218a-v2':
        raise SystemExit('not authorized scoped runtime')
    argv=['/usr/bin/taskset','-c','6',str(ROOT/'.r45-envs/ltdetr/bin/python'),'-Bu',str(d/'run.py'),arm,str(d/'result')]
    raise SystemExit(supervise(d,subprocess.Popen(argv)))
