"""Seal an already completed report-only RF2 B700 recovery. No inference or fit."""
import gzip, hashlib, json, os, resource, subprocess, time
from pathlib import Path
import numpy as np

TIC=time.monotonic()
ROOT=Path.cwd()
A=ROOT/'runs/research/rf2-a-to-f-20261216a'
R=ROOT/'runs/research/rf2-a-to-f-20261216a-report-repair'
UNIT='mmd-rf2-b-report-repair-20261216a.service'

def sha(p, decompress=False):
    h=hashlib.sha256()
    with (gzip.open(p,'rb') if decompress else p.open('rb')) as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def same(name):
    h=sha(A/name,True)
    assert sha(R/name,True)==h,name
    return h

def read(p):return json.loads(p.read_text())

def alive():
    raw=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','ActiveState','-p','SubState',
        '-p','Result','-p','MainPID','-p','ExecMainStatus','-p','CPUUsageNSec','-p','MemoryPeak',
        '-p','ExecMainStartTimestampMonotonic','-p','ExecMainExitTimestampMonotonic','-p','InvocationID'],text=True)
    return dict(z.split('=',1) for z in raw.splitlines() if '=' in z)

u=alive()
assert u['SubState']=='exited' and u['Result']=='success' and u['MainPID']=='0' and u['ExecMainStatus']=='0',u
old=[json.loads(x) for x in (A/'run.jsonl').read_text().splitlines()]
last=old[-1]; old_scores=[x for x in old if x['event']=='stage_exit' and x.get('name')=='B-score']
assert last['event']=='terminal' and last['status']=='ENGINEERING_STOP' and old_scores[-1]['exit_code']==last['exit_code']==1
assert 'TypeError: Object of type ndarray is not JSON serializable' in (A/'B-score.log').read_text()
for k in ('base','A-train','B-export'):
    a=[x for x in old if x['event']=='stage_exit' and x.get('name')==k]
    assert len(a)==1 and a[0]['exit_code']==0
gpu=next(x['gpu_lock_s'] for x in old if x['event']=='gpu_released')
assert gpu<=6300
p=(A/'src/score_b.py').read_text();new=(R/'src/score_b.py').read_text()
at="c.write(JOB/'result.json',report)"
fix="""def json_native(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x).__name__)
c.write(JOB/'result.json',json.loads(json.dumps(report,default=json_native,allow_nan=False)))"""
assert p.count(at)==1 and new==p.replace(at,fix)
assert sha(A/'src/score_b.py')=='94cbcadfc1de4bfe0c0056796a70548ee094459a43dc49bca4f2dbe5ac78b2fb'
ap_a=A/'ap_arrays.npz';ap_r=R/'ap_arrays.npz'
with np.load(ap_a,allow_pickle=False) as a,np.load(ap_r,allow_pickle=False) as b:
    assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
    assert sha(ap_a)==sha(ap_r)
    q=read(R/'result.json')
    f=a['P01']-a['P0']
    assert q['verdict']=='STOP' and q['checks']['two_pos_intervals'] is False
    assert all(v is True for k,v in q['checks'].items() if k!='two_pos_intervals')
    assert q['simple'][0]['mAP12']['ci95'][0][0]==np.quantile(f[0,1:601,0],.025)
    assert all(q['resampling'][k]['mAP12']['point']==a[k][0,0].tolist() for k in a.files)
payload={k:same(k) for k in ('unlabeled_pairs.json.gz','cluster_origins.json.gz','flow.json.gz','predictions.json.gz','winning_gt.json.gz')}
ck=read(A/'A/complete.json');b=read(A/'A/B.json')
assert sha(Path(ck['checkpoint']))==ck['sha'] and sha(A/'A/B.json.gz')==b['sha']
cpu=int(u['CPUUsageNSec'])/1e9
wall=(int(u['ExecMainExitTimestampMonotonic'])-int(u['ExecMainStartTimestampMonotonic']))/1e6
disk=sum(v.stat().st_size for v in R.rglob('*') if v.is_file() and not v.is_symlink())
me=resource.getrusage(resource.RUSAGE_SELF)
total_cpu=last['cpu_s']+cpu+me.ru_utime+me.ru_stime
assert total_cpu<=9900 and last['wall_s']+wall+time.monotonic()-TIC<=7800
assert last['disk_bytes']+disk<4*2**30
out=dict(status='RECOVERED_FROZEN_STOP',verdict=q['verdict'],checks=q['checks'],new_gpu_seconds=0,
         original_run_sha256=sha(A/'run.jsonl'),original_Bscore_sha256=sha(A/'B-score.log'),
         result_sha256=sha(R/'result.json'),ap_arrays_sha256=sha(ap_r),checkpoint_sha256=ck['sha'],
         B_candidate_sha256=b['sha'],B_export_receipt_sha256=sha(A/'A/B.json'),
         A_complete_sha256=sha(A/'A/complete.json'),original_exit_code=1,recovered_exit_code=0,
         no_retrain=True,no_new_forward=True,original_log_mutated=False,input_identity_exact=True,
         original_scoring_source_sha256=sha(A/'src/score_b.py'),report_recovery_source_sha256=sha(R/'src/score_b.py'),
         extracted_scoring_payloads_sha256=payload,A_service_terminal=last,repair_systemd=u,
         resources=dict(original_cpu_s=last['cpu_s'],repair_cpu_s=cpu,cumulative_verified_cpu_s=total_cpu,
                        original_service_s=last['wall_s'],repair_service_s=wall,
                        original_GPU_lock_s=gpu,original_peak_bytes=last['memory_peak'],
                        repair_peak_bytes=int(u['MemoryPeak']),repair_new_bytes=disk))
target=R/'verified.json'
assert not target.exists()
temp=target.with_suffix('.next')
with temp.open('x') as file:
    json.dump(out,file,allow_nan=False,indent=2);file.write('\n');file.flush();os.fsync(file.fileno())
temp.replace(target)
fd=os.open(R,os.O_RDONLY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(out,indent=2))
