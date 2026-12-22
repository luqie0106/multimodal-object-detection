"""Nomination-only budget: never imported to kill or timeout active work."""
from datetime import datetime,timezone,timedelta
T0=datetime(2026,12,22,21,32,29,tzinfo=timezone(timedelta(hours=8)))
SOFT_HORIZON=T0+timedelta(hours=14)
ARCHIVE_FREEZE=datetime(2026,12,23,22,0,0,tzinfo=T0.tzinfo)
FLOOR_BYTES=10*2**30

def nomination(now, *, whole_group_seconds, whole_group_bytes, free_bytes, archive_reserve_seconds):
    if now.tzinfo is None:
        raise ValueError('current measured TX clock must include UTC offset')
    if (any(type(n) is not int for n in (whole_group_seconds,whole_group_bytes,free_bytes,archive_reserve_seconds))
        or min(whole_group_seconds,whole_group_bytes,archive_reserve_seconds)<1 or free_bytes<0):
        raise ValueError('unknown or incomplete assembled-group forecast')
    limit=min(SOFT_HORIZON,ARCHIVE_FREEZE-timedelta(seconds=archive_reserve_seconds))
    return dict(remaining_seconds=max(0,int((limit-now).total_seconds())),
                whole_group_seconds=whole_group_seconds,available_bytes=free_bytes,
                whole_group_bytes=whole_group_bytes,disk_floor_bytes=FLOOR_BYTES)
