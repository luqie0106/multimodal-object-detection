import datetime as d, json, pathlib as p, subprocess as s,time
P=p.Path
root=P.home()/'projects/mmd'
q=root/'runs/ops/training-queue/state.json'
u=['mmd-afternoon-native-follow-20261219a.service','mmd-cpu-sidecar-guard-20261217a.service','mmd-training-queue.service','tx-monitor-xray.service','mmd-astra-h2x-step52-e10-20261219a-train.service','mmd-swinl-e6-transfer-lineage-20261219a.service','mmd-ecdet-context-wbf-bypass-20261219a.service','mmd-swinl-e6-native-box-bypass-20261219a.service']
props='ActiveState,MainPID,ControlGroup,AllowedCPUs,CPUAffinity,CPUQuotaPerSecUSec,InvocationID'
def bj():return d.datetime.now(d.timezone(d.timedelta(hours=8))).isoformat()
def rd(f):
 try:return P(f).read_text().strip()
 except OSError:return None
def cdict(f):
 z=rd(f)
 return {k:int(v) for k,v in (r.split()[:2] for r in z.splitlines())} if z else {}
def psi(f):
 z=rd(f)
 return {row.split()[0]:{k:(int(v) if k=='total' else float(v)) for q in row.split()[1:] for k,v in (q.split('='),)} for row in z.splitlines()} if z else {}
def st():
 return {row.split()[0]:list(map(int,row.split()[1:9])) for row in rd('/proc/stat').splitlines() if row.startswith('cpu')}
def cginfo(a):
 return dict(stats=cdict(a/'cpu.stat'),psi=psi(a/'cpu.pressure'),cpu_max=rd(a/'cpu.max'),cpuset=rd(a/'cpuset.cpus.effective'))
def now(groups):
 v=cdict('/proc/vmstat');m=cdict('/proc/meminfo')
 return dict(time=bj(),mono=time.monotonic(),cores=st(),host={a:psi('/proc/pressure/'+a) for a in ('cpu','io','memory')},groups={k:cginfo(g) for k,g in groups.items()},memGiB=round(m['MemAvailable:']/1048576,4),swap=[v['pswpin'],v['pswpout']])
def props1(x):
 d=dict(line.split('=',1) for line in s.check_output(['systemctl','--user','show',x,'-p',props],text=True,timeout=6).splitlines())
 pid=int(d['MainPID'])
 if pid:
  t=rd('/proc/%d/status'%pid)
  d['proc_mask']=next(row.split(':',1)[1].strip() for row in t.splitlines() if row.startswith('Cpus_allowed_list:'))
 return d
zs={x:props1(x) for x in u}
gs={}
for n,z in zs.items():
 if z['ControlGroup']:
  a=P('/sys/fs/cgroup')/z['ControlGroup'].lstrip('/')
  gs[n]=a; gs.setdefault('app_slice',a.parent);gs.setdefault('service_manager',a.parent.parent)
r=json.loads(q.read_text())
assert r['pause_policy']==dict(manual=True,system=None) and len(r['tasks'])==198 and not r.get('release_fence') and not any(t['status']=='running' for t in r['tasks'])
t0=now(gs)
out=dict(begin=t0['time'],units=zs,topology={str(i):rd('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%i) for i in range(16)},intervals=[],initial=t0)
before=t0
for k in range(3):
 time.sleep(max(0,t0['mono']+(k+1)*10-time.monotonic()))
 act=now(gs);dt=act['mono']-before['mono']
 def busy(x,y):
  ds=[a-b for a,b in zip(x,y)]
  return round(100*(1-(ds[3]+ds[4])/sum(ds)),4)
 delta={}
 for n in gs:
  n0=before['groups'][n];a=act['groups'][n];c=a['stats'];b=n0['stats']
  delta[n]={'mean_cores':round((c.get('usage_usec',0)-b.get('usage_usec',0))/(dt*1000000),6),'periods':c.get('nr_periods',0)-b.get('nr_periods',0),
      'n_throttled':c.get('nr_throttled',0)-b.get('nr_throttled',0),'throttled_usec':c.get('throttled_usec',0)-b.get('throttled_usec',0),
      'psi':a['psi'],'cpu_max':a['cpu_max'],'cpuset':a['cpuset']}
 hp=act['host']
 out['intervals'].append(dict(time=act['time'],dt=dt,busy={n:busy(act['cores'][n],before['cores'][n]) for n in act['cores']},host=hp,host_cpu_some_pct_over_interval=100*(hp['cpu']['some']['total']-before['host']['cpu']['some']['total'])/(dt*1000000),cgroup_delta=delta,memGiB=act['memGiB'],swap_delta=[a-b for a,b in zip(act['swap'],before['swap'])],
      current_original_psi_gate=hp['cpu']['some']['avg10']<4 and hp['io']['full']['avg10']<1 and hp['memory']['some']['avg10']<1))
 before=act
out['after_units']={x:props1(x) for x in u}
out['final_queue_manual']=json.loads(q.read_text())['pause_policy']
print(json.dumps(out,indent=2))
