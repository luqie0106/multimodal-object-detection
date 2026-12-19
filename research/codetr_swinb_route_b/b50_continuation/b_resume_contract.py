"""Bind a new owner-approved B execution to one exact prior released checkpoint."""
from pathlib import Path
import math
from b50_guard import ROOT,check,read
from b_epoch_hold import STOP,released_hold,released_window
from b_day_window import WINDOW_STOP

def prior_rolling(q,block,lock,cpu,wall):
    src=q['prior_rolling']
    if set(src)!={'block','fit_release_sha256','fit_permit_sha256','readback_sha256','checkpoint_sha256'}:
        raise ValueError('prior rolling approvals need explicit independent digest pins')
    d=Path(src['block']).resolve(strict=True)
    if d==block or not d.is_relative_to(ROOT/'runs/research') or d.name!='block-20':
        raise ValueError('new run must never modify its released predecessor')
    prev=read(check(d/'fit.permit.json',src['fit_permit_sha256']))
    z=read(check(d/'fit-release.json',src['fit_release_sha256']))
    v=z.get('last_eligible_verified_rolling')
    start=q['approved_epoch_pair'][0]
    rpath=check(d/'epoch-control'/'verified'/f'epoch-{start:02d}.json',src['readback_sha256'])
    if (not v or v['epoch']!=start or v['sha256']!=src['checkpoint_sha256'] or v['reader_sha256']!=src['readback_sha256']
        or v['fit_permit_sha256']!=src['fit_permit_sha256'] or prev['run_token']==q['run_token']
        or z['outcome'] not in (STOP,WINDOW_STOP,'ENGINEERING_OR_RESOURCE_STOP') or z['gpu_released'] is not True
        or (d/'fit/latest.ckpt').is_symlink() or read(rpath)['epoch']!=start
        or v['file']!=str(d/'fit/latest.ckpt')):
        raise ValueError('not the actual latest complete epoch from a released prior run')
    if z['outcome']==STOP and released_hold(d,prev) is None:raise ValueError('prior hold not physically released')
    if z['outcome']==WINDOW_STOP and released_window(d,prev) is None:
        raise ValueError('prior day-window hold not physically released')
    def used(metric,key,limit):
        m=z[metric];g=prev[key]
        if not isinstance(m,(float,int)) or not 0<m<=limit or not 0<=g<limit:
            raise ValueError('no authenticated cumulative clocks remain')
        u=math.ceil(m+g)
        if u>=limit:raise ValueError('cumulative approved training budget exhausted')
        return u
    g=used('actual_train_slice_lease_s','previous_total_gpu_seconds',lock)
    c=used('conservative_training_cpu_debit_s','previous_total_cpu_core_s',cpu)
    w=used('actual_train_slice_lease_s','previous_total_wall_s',wall)
    return dict(prior_kind='sealed_rolling_resume',prior_checkpoint=v['file'],
          prior_checkpoint_sha256=src['checkpoint_sha256'],prior_rolling_release_sha256=src['fit_release_sha256'],
          prior_readback_sha256=src['readback_sha256'],prior_fit_permit_sha256=src['fit_permit_sha256'],
          previous_total_gpu_seconds=g,previous_total_cpu_core_s=c,previous_total_wall_s=w,
          segment_gpu_seconds=lock-g,remaining_train_cpu_core_s=cpu-c,remaining_train_wall_s=wall-w)
