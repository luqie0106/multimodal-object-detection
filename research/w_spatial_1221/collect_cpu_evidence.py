"""Generate a shareable scalar-only summary; never copy readback cursors/checkpoints."""
from pathlib import Path
import hashlib,json,sys
G=Path(sys.argv[1])
A=('W-T','W-S')
def read(p):
    return json.loads(p.read_bytes())
def sh(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def allow(z,names):
    return {n:z[n] for n in names if n in z}
p=G/'geometry.json';g=read(p);geom={}
for a in A:
    group=[o for b in g['rows'] if b['arm']==a for o in b['objects']]
    enabled=[v for v in group if v['enabled']]
    geom[a]=dict(exercised_images=len(group),active_warp=len(enabled),
        active_flipped=sum(v['flip'] for v in enabled),
        max_roundtrip_edge_px=max(v['roundtrip_px'] for v in enabled),
        max_real_grid_sample_rgb_diff=max(v['pixel_sample_abs_diff'] for v in enabled))
m=G/'native.json';base=dict(geometry_sha256=sh(p),geometry=geom)
if m.exists():base.update(native=read(m),native_sha256=sh(m))
results={}
for a in ('common',*A):
    files={k:v for k,v in [('update',G/a/'commit.json'),('reader',G/a/'readback.json'),('resume',G/(a+'-resume.json'))] if v.exists()}
    if len(files)==0:continue
    d={k:dict(source_file_sha256=sh(v)) for k,v in files.items()}
    for k,v in files.items():
        row=read(v)
        if k=='reader':
            fields=('status','scope','optimizer_steps','optimizer_slots','model_loaded','optimizer_loaded','rng_restored_cpu',
                    'cuda_initialized','checkpoint_sha256','sha_and_load_s')
            d[k].update(allow(row,fields))
            if 'update' in files:
                d[k]['independent_pid_verified']=row['pid']!=read(files['update'])['pid']
        else:
            fields=('scope','arm','from_step','to_step','loss','gradient','parameter_max_abs','ema_max_abs','flipped_images',
                    'warped_images','optimizer_slots','original_batch','lrs','source_sha','sha256','cuda_used',
                    'cpu_s','wall_s','rss_kib','cpu_rng_and_state_verified','original_cuda_rng_dormant_carried')
            d[k].update(allow(row,fields))
    results[a]=d
base['CPU_updates']=results
base['both_real_arms_persisted_read_and_resumed']=all(
    a in results and all(mode in results[a] for mode in ('update','reader','resume')) and
    results[a]['update']['arm']==a and results[a]['update']['from_step']==7001 and
    results[a]['update']['to_step']==7002 and results[a]['update']['warped_images']>0 and
    results[a]['reader']['status']=='PASS' and results[a]['reader']['independent_pid_verified'] and
    results[a]['update']['sha256']==results[a]['reader']['checkpoint_sha256']==results[a]['resume']['source_sha'] and
    results[a]['resume']['from_step']==7002 and results[a]['resume']['to_step']==7003 for a in A
)
print(json.dumps(base,sort_keys=True,indent=1,allow_nan=False))
