"""CPU-only verification of the original receipt plus recovered systemd accounting."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

P=Path(__file__).resolve().parent/'evidence/last-stage'
G=1<<30
PINS={
 'inputs.json':'f663f8fae54cbe0533bdfa2bedf4651f8bed67da7356385b282c14be4b1c1ed5',
 'preflight.json':'44b97e44812c8b4e18899f63117f4022324c219e1d0f93cf057718d9bd9b93f8',
 'complete.json':'bc644e1b52a90ab48f1b7c8503eeb1ef422b0e828ab50722d20ed1eccad9c3a9',
 'result/finished.json':'3cafa326ae756013a134cec159582e887e561d4ba378009f342c6fbe77af124a',
 'result/progress.json':'2061ee51f6adadf41c8f2777ce110ea740dbcd6d026a922fff9da6ff5f39b22a',
}
def read(name):
    b=(P/name).read_bytes()
    if name in PINS and sha256(b).hexdigest()!=PINS[name]:raise ValueError('drift: '+name)
    return json.loads(b)

def main():
    read('inputs.json')
    term=read('complete.json'); p=read('preflight.json')
    actual=read('result/finished.json'); progress=read('result/progress.json')
    start,end=read('systemd-accounting.json')
    assert start['USER_INVOCATION_ID']==end['USER_INVOCATION_ID']=='5c35c15640434994a61da27405ad6445'
    assert term['finished_sha256']==PINS['result/finished.json'] and term['progress_sha256']==PINS['result/progress.json']
    assert term['manifest_sha256']==p['manifest_sha256']==PINS['inputs.json']
    assert term['preflight_sha256']==PINS['preflight.json']
    assert term['outcome']=='ENGINEERING_OR_RESOURCE_STOP' and term['service_cpu_seconds'] is None
    assert term['error'] is None and term['worker_exit']==0 and term['safe_for_next'] and term['clean']['apps']==[]
    assert term['owner']=='Sentinel_410363bb54f8819181842a1457caf227' and term['profile']=='last_stage'
    assert not any(term[k] for k in ('ap_measured','fit_started','h600_read','test1000_read'))
    assert actual['profile']=='last_stage' and actual['scope']=='probe' and actual['final_sha256'] is None
    steps=progress['latest']; assert [s['update'] for s in steps]==list(range(1,11))
    for i,s in enumerate(steps,1):
        assert s['calls']['fused_forward']==s['calls']['fused_backward']==48*i and s['calls'].get('cpu_reference',0)==0
        assert s['fp32_hungarian']==14*i and s['gradient_groups']['swin_stage_3']>0
    secs=[s['seconds'] for s in steps];warm=secs[:2];steady=secs[2:]
    med=median(steady); estimate=1.2*(7000*med+600)
    peak=max(s['reserved'] for s in steps); alloc=max(s['allocated'] for s in steps)
    assert warm==actual['first_two_seconds'] and med==actual['steady']['median'] and estimate==actual['steady']['forecast_10e_seconds_including_20pct']
    assert actual['can_propose_10e'] and estimate<=210*60 and peak<=6.75*G
    cpu=int(end['CPU_USAGE_NSEC'])/1e9
    host_mem=int(end['MEMORY_PEAK'])
    clock=(int(end['__MONOTONIC_TIMESTAMP'])-int(start['__MONOTONIC_TIMESTAMP']))/1e6
    assert cpu>0 and clock<600 and host_mem<=9*G and int(end['MEMORY_SWAP_PEAK'])==0
    assert term['gpu_lock_seconds']<=360 and term['release_wall_seconds']+p['wall_seconds']+p['initial_wall_bound_seconds']<600
    conservative_cpu=cpu+p['counted_preflight_cpu_seconds']+term['release_wall_seconds']
    assert conservative_cpu<600 and term['new_disk_bytes']<=.25*G
    print(json.dumps(dict(review='TEN_REAL_UPDATES_ADMISSION_PASS_ACCOUNTING_RECOVERED_NO_RERUN',original_receipt_unchanged=PINS['complete.json'],
       steps_seconds=secs,median_seconds=med,warm_range_seconds=warm,samples_per_second=2/med,
       projected_train1400_epoch_minutes=700*med/60,forecast_10e_gpu_minutes_with_margin=estimate/60,
       peak_allocated_gib=alloc/G,peak_reserved_gib=peak/G,service_cpu_seconds=cpu,
       conservative_total_cpu_seconds=conservative_cpu,service_wall_seconds_from_journal_events=clock,
       gpu_lock_seconds=term['gpu_lock_seconds'],host_peak_gib=host_mem/G,swap_bytes=0,
       fused_forward=480,fused_backward=480,fallback=0,ap_measured=False,authorization_to_train=False),indent=2))
if __name__=='__main__':main()
