"""Strict, durable higher-priority plan scope for the N3 continuation."""
from admission import pin

CONTRACT='46806bce35e5bf98c468adea6cd7dae73f2c56d9'
SOFT_WINDOW='Sentinel_f614205b7d488191b611c7de6cf1f361'
GROUPS={'N1a':('T','C'),'N1b':('H','S'),'N2a':('O','C'),'N2b':('T','S')}
SCIENTIFIC_COMPLETE='SCORED_COMPLETE'
WITHDRAWN='WHOLE_GROUP_NOT_STARTED_AND_WITHDRAWN'
TECH_CLOSED='INDEPENDENT_TECHNICAL_CLOSURE'


def verify_plan(plan, q, arm_done, untouched, withdrawal_verify, technical_verify):
    """External callbacks verify live native and scorer files, not trust aggregate status flags.

    Plan itself is sealed and supplied by calling code. Any missing/unknown data remains open.
    """
    if (plan.get('schema')!='N3_R5_HIGHER_PRIORITY_PLAN_V1' or plan.get('contract_commit')!=CONTRACT
        or plan.get('schedule_authority')!=SOFT_WINDOW or set(plan.get('groups',{}))!=set(GROUPS)
        or plan.get('kills_running_on_elapsed_time') is not False):
        raise ValueError('higher-priority plan identity incomplete')
    out={}
    for g,arms in GROUPS.items():
        r=plan['groups'][g]
        declared=r.get('status')
        out[g]='HOLD'
        try:
            if declared==SCIENTIFIC_COMPLETE:
                if list(r['arms'])!=list(arms) or set(r['evidence'])!=set(arms):
                    raise ValueError('wrong controlled arms')
                if all(arm_done(q,g,k,r['evidence'][k]) for k in arms):
                    out[g]=SCIENTIFIC_COMPLETE
            elif declared==WITHDRAWN:
                ev=pin(r['evidence_path'],r['evidence_sha256'])
                if (ev.get('group')==g and ev.get('status')=='SKIPPED_BUDGET'
                    and untouched(q,g,arms) and withdrawal_verify(plan,g,ev)):
                    out[g]=WITHDRAWN
            elif declared==TECH_CLOSED:
                ev=pin(r['evidence_path'],r['evidence_sha256'])
                if (ev.get('group')==g and ev.get('status')==TECH_CLOSED
                    and ev.get('technical_non_scientific_only') is True and technical_verify(plan,q,g,ev)):
                    out[g]=TECH_CLOSED
        except (KeyError,OSError,ValueError,TypeError):
            out[g]='HOLD'
    return out
