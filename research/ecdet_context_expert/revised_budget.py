"""Exact owner-approved fresh branch after #193 FIRST32 stop; historical files read-only."""
from pathlib import Path
import json,math,time
from checkpoint import sha,publish

AUTH='Sentinel_66db3b437c6c8191be58d859e08dc9ab'
BASE_ID='ecdet-x-context-paired-20261219a'
RUN_ID=BASE_ID+'-r1'
PRIOR_TERMINAL='ac0aab60996d0277606613f8ad2be180dc42d589aa964586d28754eef768670d'
PREP_AUTH='Sentinel_e7a7762dcd6c8191807674b0af9cf0a5'
APPROVED_TOTAL={'gpu_seconds':2520,'cpu_core_seconds':3600,'wall_seconds':3900,
                'memory_bytes':9<<30,'max_reserved_cuda_bytes':6<<30,'swap':0,'new_disk_bytes':5<<30}
DEBIT={'gpu':29.50261731581122,'cpu':27.326956,'wall':35.11489478981184}


def previous(root):
    old=Path(root)/'runs/research'/BASE_ID
    receipt=old/'gpu-terminal.json'
    assert sha(receipt)==PRIOR_TERMINAL
    r=json.loads(receipt.read_text())
    assert r['outcome']=='ENGINEERING_STOP' and r['gpu_release_safe'] and r['exit_code']==1 and r['seal_sha'] is None
    assert math.isclose(r['gpu_lock_s'],DEBIT['gpu']) and math.isclose(r['active_wall_s'],DEBIT['wall'])
    assert math.isclose(r['measured_cpu_s']+r['prep_cpu_s'],DEBIT['cpu'])
    assert not any((old/'arms').rglob('*.pth')) and not (old/'export-seal.json').exists()
    # Don't restage the old run: only its immutable failure and true prior CPU proof are read.
    return old,r


def bounded_projection(monotonic_times,start,arm,epoch0,deadline):
    """One-off cold time spent once, retained exact arm dose, 24 observed warm intervals."""
    assert len(monotonic_times)==32 and arm in ('ORDINARY','CONTEXT') and epoch0 in (0,1)
    intervals=[b-a for a,b in zip(monotonic_times[7:31],monotonic_times[8:32],strict=True)]
    assert min(intervals)>0 and monotonic_times[0]>start
    sorted_late=sorted(intervals)
    per_update=max(sum(intervals)/24,sorted_late[17])
    steps_left=1400-epoch0*700-32+(1400 if arm=='ORDINARY' else 0)
    # Reuse actual analogous native prior, but budget the new chunked export deliberately above it.
    export_s=2*300
    save_s=18*((2-epoch0)+(2 if arm=='ORDINARY' else 0))
    setup_s=35 if arm=='ORDINARY' else 0
    time_needed=per_update*1.08*steps_left+export_s+save_s+setup_s
    available_from_last=deadline-monotonic_times[-1]
    return dict(outcome='WITHIN_PROJECTED_SCOPE' if time_needed<=available_from_last else 'PROJECTED_RESOURCE_STOP',arm=arm,
          actual_updates_in_this_prefix=32,cold_first8_s=monotonic_times[7]-start,late_24_mean_s=sum(intervals)/24,
          late_24_p75_s=sorted_late[17],late_24_range_s=[min(intervals),max(intervals)],
          planning_steady_s=per_update,training_updates_remaining_both_arms=steps_left,
          future_other_arm_setup_s=setup_s,remaining_independent_save_s=save_s,
          both_native_export_reserved_s=export_s,projection_extra_factor=1.08,
          overall_need_s=time_needed,approved_window_left_s=available_from_last)
