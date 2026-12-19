import datetime as dt,json,statistics,sys
from pathlib import Path
loc=Path(sys.argv[1]);z=[json.loads(s) for s in loc.read_text().splitlines()]
assert len(z)==9 and z[0]['intervals']==6 and z[-1]['end'] and z[0]['actual_unit']==z[-1]['train_identity_unchanged']
head,rows,end=z[0],z[1:-1],z[-1]
def cpu(a,b):
    d=[q-p for p,q in zip(a[:8],b[:8],strict=True)]
    n=sum(d)
    return [100*(n-d[3]-d[4])/n,100*d[4]/n]
def med(l):return min(l),statistics.mean(l),max(l)
def pressure(l,scope,k='some'):return [r['pressure'][scope][k]['avg10'] for r in l]
interval=[]
for q,p in zip(rows[:-1],rows[1:],strict=True):
    n=(p['monotonic_ns']-q['monotonic_ns'])/1e9
    assert 9.85<n<10.15
    g=[]
    for a,b in zip(q['cgroups'],p['cgroups'],strict=True):
        a0,b0=a['cpu_stat'],b['cpu_stat'];d={k:int(b0[k])-int(a0[k]) for k in a0.keys()&b0.keys()}
        g.append(dict(path=a['path'],actual_cores=d['usage_usec']/1e6/n,quota=a['cpu_max'],cpuset=a['cpuset'],
           periods=d.get('nr_periods'),throttled=d.get('nr_throttled'),throttled_usec=d.get('throttled_usec'),
           psi_delta_pct=(b['cpu_pressure']['some']['total']-a['cpu_pressure']['some']['total'])/1e4/n))
    interval.append(dict(seconds=n,cpu={k:cpu(q['proc_stat'][k],p['proc_stat'][k]) for k in q['proc_stat']},
         cgroups=g,sys_cpu_psi_interval_pct=(p['pressure']['cpu']['some']['total']-q['pressure']['cpu']['some']['total'])/1e4/n,
         pswp={k:p['vm'][k]-q['vm'][k] for k in q['vm']},
         disk_sector_diff={k:int(p['disk'].split()[i])-int(q['disk'].split()[i]) for i,k in [(2,'read'),(6,'write')]}))
seconds=lambda x:dt.datetime.fromtimestamp(x/1e9,dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
s=dict(window_local=[seconds(rows[0]['real_ns']),seconds(rows[-1]['real_ns'])],status_invocation=head['actual_unit'],
  result_class='ACTUAL_READ_ONLY_WINDOW_SAME_ACTIVE_TRAIN_IDENTITY',
  interval_counters=interval,cpu_busy_min_mean_max={k:med([i['cpu'][k][0] for i in interval]) for k in interval[0]['cpu']},
  system_psi_avg10={s:{k:med(pressure(rows,s,k)) for k in rows[0]['pressure'][s]} for s in rows[0]['pressure']},
  gpu_driver_samples=[r['gpu'] for r in rows],
  memory_gib=med([r['mem_bytes']['MemAvailable']/2**30 for r in rows]),
  pswp_total={k:rows[-1]['vm'][k]-rows[0]['vm'][k] for k in rows[0]['vm']},
  original_registry_first={k:dict(cpu=v['cpus'],mib=v['memory_ceiling']/2**20,age_s=rows[0]['real_ns']/1e9-v['reserved_at']) for k,v in rows[0]['original_reservations'].items()},
  emitted_log=[dict(recent=r['training_log']['last_revisions'],
        file_time=seconds(r['training_log']['mtime_ns'])) for r in rows if r['training_log']['last_revisions']],
  sample_overhead_ms=med([r['sample_elapsed_ms'] for r in rows]))
print(json.dumps(s,indent=2))
