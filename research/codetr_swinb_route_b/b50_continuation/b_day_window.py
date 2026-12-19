"""Signed Beijing GPU admission envelope, reviewed separately from model/LR bytes."""
from datetime import datetime,timedelta,timezone
import math
import time

TZ=timezone(timedelta(hours=8))
DAY_OWNER='Sentinel_13eff4a5551c8191adfb26ca25ec96ef'
EXTENSION='Sentinel_8f15d4a923e8819190ef26d231177e26'
WINDOW_STOP='STOPPED_AT_APPROVED_DAY_WINDOW_EPOCH_BOUNDARY'
NO_START='DEFERRED_NO_COMPLETE_EPOCH_IN_APPROVED_DAY_WINDOW'
BASE_E20_AUTH='Sentinel_47898b6db79c8191aedd2854f9e226e9'
SCOPE='MMD_B_DAY_WINDOW_20261219_ONE_FROZEN_E10_TO_E20'


def ts(h):
    return datetime(2026,12,19,h,0,tzinfo=TZ).timestamp()

FROZEN_WINDOW=dict(scope=SCOPE,time_zone='UTC+08:00',open_unix=ts(15),preferred_unix=ts(21),hard_unix=ts(22),
                   day_owner=DAY_OWNER,extension_owner=EXTENSION,original_recipe_owner=BASE_E20_AUTH)
# Old formal B used ~.85 s/effective step (700); 700 s includes model warm
# effect, checkpoint, independent open and conservative process cleanup.
FIRST_EPOCH_END_TO_END=740.
H600_FWD_ESTIMATE=420.
TEARDOWN_S=10.


def validate(p):
    if p.get('day_window')!=FROZEN_WINDOW:
        raise ValueError('wrong signed 15:00 / 21:00 preferred / 22:00 hard Beijing window')
    return FROZEN_WINDOW


def remaining_wall(p,now=None):
    v=validate(p); x=time.time() if now is None else float(now)
    if not math.isfinite(x):raise ValueError('invalid wall clock')
    return v['hard_unix']-x


def decision(p,next_epoch,observed=None,phase_remaining=None,now=None,*,export=False):
    w=validate(p)
    n=time.time() if now is None else float(now)
    if not math.isfinite(n):raise ValueError('invalid decision clock')
    if next_epoch is not None and not p['prior_epoch']<next_epoch<=20:
        raise ValueError('not an eligible original B epoch')
    if export and next_epoch is not None:raise ValueError('export is independent of next training epoch')
    if not export and next_epoch is None:raise ValueError('missing actual next training epoch')
    if observed is not None and (not math.isfinite(observed) or observed<=0):
        raise ValueError('last truly sealed elapsed measurement required')
    if phase_remaining is not None and not math.isfinite(phase_remaining):
        raise ValueError('invalid phase deadline')
    # Use the actual prior whole epoch including unique independent open, not
    # per-update cold setup or optimistic last batch. Never exceed original
    # resource limits; subtraction is real device/wall teardown headroom.
    estimate=H600_FWD_ESTIMATE if export else FIRST_EPOCH_END_TO_END if observed is None else max(630.,observed*1.12+16.)
    until_hard=w['hard_unix']-n
    effective=min(until_hard,float('inf') if phase_remaining is None else phase_remaining)
    allowed=w['open_unix']<=n and estimate+TEARDOWN_S<=effective
    state='ADMIT_WITHIN_21_PREFERRED' if allowed and n+estimate+TEARDOWN_S<=w['preferred_unix'] else (
          'ADMIT_WITHIN_EXPLICIT_22_EXTENSION' if allowed else
          'NOT_YET_OPEN' if n<w['open_unix'] else
          'NO_COMPLETE_UNIT_BEFORE_22_HARD' if estimate+TEARDOWN_S>until_hard else
          'NO_COMPLETE_UNIT_IN_REMAINING_APPROVED_PHASE')
    return dict(admitted=allowed,decision=state,next_epoch=next_epoch,export=export,observed_full_epoch_s=observed,
                estimated_complete_s=estimate,teardown_s=TEARDOWN_S,observed_unix=n,
                hard_unix=w['hard_unix'],preferred_unix=w['preferred_unix'],phase_remaining_s=phase_remaining,
                effective_available_s=effective,extension_grant=EXTENSION)
