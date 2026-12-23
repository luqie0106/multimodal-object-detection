"""Condition-driven N3 continuation state machine. Returns a single advisory action."""
from decision import decide, CLOSED

PLAN_GROUPS={'N1a','N1b','N2a','N2b'}
GPU_ACTIVE={'ACTIVE_NATIVE','STARTED_VALID_CHECKPOINT'}


def budget_ok(b):
    if not isinstance(b,dict):
        return 'WAIT_BUDGET'
    v=tuple(b.get(x) for x in ('remaining_seconds','whole_group_seconds','available_bytes','whole_group_bytes','disk_floor_bytes'))
    if (any(type(x) is not int or x<0 for x in v) or not v[1] or not v[3] or v[4]<10*1024**3):
        return 'ERROR_BUDGET'
    return None if (b.get('time_budget_waived') is True or v[0]>=v[1]) and v[2]>=v[3]+v[4] else 'WAIT_WHOLE_GROUP_BUDGET'


def before_gpu(s,phase):
    u=s.get('upstream') or {}
    if set(u)!=PLAN_GROUPS or any(x not in CLOSED for x in u.values()):
        return 'WAIT_PRIORITY_PLAN'
    if s.get('production_due') is not False or s.get('no_native_fence') is not True:
        return 'WAIT_PRODUCTION'
    if s.get('cpu_admission_'+phase) is not True:
        return 'WAIT_CPU_ADMISSION'
    return budget_ok(s.get('budget_'+phase))


def next_action(s):
    a,b=s.get('a_gpu'),s.get('b_gpu')
    # Already admitted or completed activity is not cut off by the planning window.
    if b in GPU_ACTIVE:return 'TRACK_B_NATIVE_EXISTING'
    if s.get('b_smoke')=='ACTIVE_NATIVE':return 'TRACK_B_SMOKE_NATIVE'
    if b=='COMPLETE_VERIFIED':
        bs=s.get('b_score')
        if bs=='COMPLETE_VERIFIED':return 'CLOSE_COMPLETE'
        if bs=='ACTIVE':return 'TRACK_B_CPU_EXISTING'
        if bs=='UNSTARTED' and s.get('cpu_resources') is True:return 'START_B_CPU_CLOSURE'
        return 'HOLD_B_CPU_CLOSURE'
    if b not in ('UNSTARTED','ZERO_DEFER_VERIFIED',None):return 'HOLD_B_NATIVE_ERROR'
    if a in GPU_ACTIVE:return 'TRACK_A_NATIVE_EXISTING'
    if s.get('a_smoke')=='ACTIVE_NATIVE':return 'TRACK_A_SMOKE_NATIVE'
    if a not in ('UNSTARTED','ZERO_DEFER_VERIFIED','COMPLETE_VERIFIED',None):return 'HOLD_A_NATIVE_ERROR'
    if a!='COMPLETE_VERIFIED':
        hold=before_gpu(s,'a')
        if hold:return hold
        sa=s.get('a_smoke')
        if sa=='ACTIVE_NATIVE':return 'TRACK_A_SMOKE_NATIVE'
        if sa in ('UNSTARTED','ZERO_DEFER_VERIFIED',None):return 'NOMINATE_A_SMOKE'
        if sa!='COMPLETE_VERIFIED':return 'HOLD_A_SMOKE_FAILURE'
        return 'NOMINATE_A_REARM' if a=='ZERO_DEFER_VERIFIED' else 'NOMINATE_A_GPU'
    sa=s.get('a_score')
    if sa=='ACTIVE':return 'TRACK_A_CPU_EXISTING'
    if sa=='UNSTARTED' and s.get('cpu_resources') is True:return 'START_A_CPU_ANALYSIS'
    if sa!='COMPLETE_VERIFIED':return 'HOLD_A_CPU_ANALYSIS'
    d=decide(s.get('analysis_receipt'),s.get('upstream') or {},s.get('budget_b'),s.get('production_due'))
    if d=='SKIP_SCIENCE':return 'CLOSE_A_SKIP_B_SCIENCE'
    if d!='NOMINATE_R5':return d
    hold=before_gpu(s,'b')
    if hold:return hold
    sb=s.get('b_smoke')
    if sb=='ACTIVE_NATIVE':return 'TRACK_B_SMOKE_NATIVE'
    if sb in ('UNSTARTED','ZERO_DEFER_VERIFIED',None):return 'NOMINATE_B_SMOKE'
    if sb!='COMPLETE_VERIFIED':return 'HOLD_B_SMOKE_FAILURE'
    return 'NOMINATE_B_REARM' if b=='ZERO_DEFER_VERIFIED' else 'NOMINATE_B_GPU'
