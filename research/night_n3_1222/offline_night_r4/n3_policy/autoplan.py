"""Derive higher-priority plan closure locally from exact native and official score files."""
from pathlib import Path
from admission import pin,checked_read
from receipts import gpu_complete,official_n1_n2_arm,stable
from upstream import GROUPS,CONTRACT,SOFT_WINDOW,SCIENTIFIC_COMPLETE,WITHDRAWN,TECH_CLOSED


def derive(q, policy, approved_alternatives):
    if (policy.get('schema')!='N3_R5_UPSTREAM_ARTIFACT_POLICY_V1'
        or policy.get('contract_commit')!=CONTRACT or policy.get('schedule_authority')!=SOFT_WINDOW
        or set(policy.get('groups',{}))!=set(GROUPS)):
        raise ValueError('not the pinned exact upstream plan')
    rows={}
    for group,arms in GROUPS.items():
        pol=policy['groups'][group]
        expected='n1-freeanchor' if group.startswith('N1') else 'n2'
        current={}
        for arm in arms:
            r=pol.get('arms',{}).get(arm)
            current[arm]={'state':'WAIT_UNBOUND_SPEC'}
            if not r:
                continue
            try:
                spec=pin(r['spec_path'],r['spec_sha256'])
                if spec['id']!=r['task_id'] or r['family']!=expected:
                    raise ValueError('upstream lane spec mismatch')
                matches=[t for t in q['tasks'] if t['spec']['id']==spec['id']]
                if not matches:
                    current[arm]={'state':'WAIT_NATIVE_NOT_REGISTERED'}
                    continue
                if len(matches)!=1 or matches[0]['spec']!=spec:
                    raise ValueError('wrong canonical upstream native spec')
                native=matches[0]
                if native['status'] in ('running','queued'):
                    current[arm]={'state':'WAIT_NATIVE','native_state':native['status']}
                    continue
                term,_=gpu_complete(q,spec['id'],spec)
                if not Path(r['score_path']).is_file():
                    current[arm]={'state':'WAIT_OFFICIAL_SCORE','native_terminal_sha256':term}
                    continue
                score,_=official_n1_n2_arm(q,arm,expected,spec,r['score_path'],None,term)
                release=r.get('scorer_exit_path')
                if release:
                    if not Path(release).is_file():
                        current[arm]={'state':'WAIT_DURABLE_SCORER_EXIT','native_terminal_sha256':term}
                        continue
                    _,ex=stable(release)
                    if (ex.get('task_id')!=spec['id'] or ex.get('gpu_terminal_sha256')!=term
                        or ex.get('official_score_sha256')!=score or not isinstance(ex.get('systemd_invocation'),str)
                        or not __import__('re').fullmatch(r'[a-f0-9]{32}',ex['systemd_invocation'])
                        or type(ex.get('exit_code')) is not int or ex['exit_code']!=0
                        or ex.get('completion_policy')!='actual_subprocess_zero_then_verified_arrays'):
                        raise ValueError('official scorer exited unproven')
                current[arm]=dict(state='SCORED',task_id=spec['id'],native_terminal_sha256=term,
                                  score_receipt_sha256=score)
            except (ValueError,OSError,KeyError,TypeError):
                current[arm]={'state':'HOLD_BAD_OR_FAILED_EVIDENCE'}
        if all(v.get('state')=='SCORED' for v in current.values()):
            rows[group]=dict(status=SCIENTIFIC_COMPLETE,arms=current)
        else:
            # These narrowly scoped exceptions are independent sealed evidence derived by
            # the budget and technical validators, never the lack of a task or a negative score.
            approved=approved_alternatives.get(group)
            if approved and approved.get('status') in (WITHDRAWN,TECH_CLOSED) and 'evidence_sha256' in approved:
                rows[group]=dict(status=approved['status'],arms=current,closure_evidence_sha256=approved['evidence_sha256'])
            else:
                rows[group]=dict(status='HOLD',arms=current)
    return rows


def approved_closures(q, policy, refs):
    """Group alternatives only when their exact authority and corroborating audit were pinned.

    Ordinary (positive or negative) scores are never read or consulted here.
    """
    result={}
    n=['N1a','N1b','N2a','N2b']
    for g in reversed(n):
        node=refs.get(g)
        if node is None:
            continue
        try:
            r=pin(node['path'],node['sha256'])
            review=pin(node['independent_path'],node['independent_sha256'])
            if (r['schema']!='N3_R5_UPSTREAM_CLOSURE_EVIDENCE_V1' or r['group']!=g
                or r['scope_authority']!=SOFT_WINDOW or r['arms']!=list(GROUPS[g])
                or review['subject_sha256']!=node['sha256'] or review['group']!=g
                or review['technical_or_budget_not_scientific'] is not True or review['outcome']!='VERIFIED'):
                continue
            specs=policy['groups'][g]['arms']
            if set(specs)!=set(GROUPS[g]):
                continue
            want={specs[a]['task_id'] for a in GROUPS[g]}
            observed=[t for t in q['tasks'] if t['spec']['id'] in want]
            untouched=all(t.get('status') in ('queued','cancelled','skipped') and not t.get('started')
                          and not t.get('pid') and t.get('stage')==0 for t in observed)
            rank=n.index(g)
            if r.get('reason')=='SKIPPED_BUDGET':
                if (not untouched or r.get('actual_whole_group_fit') is not False
                    or r.get('group_never_started') is not True or r.get('withdrawal_order')!=list(reversed(n[rank:]))
                    or any(k not in result for k in n[rank+1:])):
                    continue
                result[g]=dict(status=WITHDRAWN,evidence_sha256=node['sha256'])
            elif r.get('reason')==TECH_CLOSED:
                if (r.get('technical_non_scientific_only') is not True or not r.get('native_failure_receipt_sha256')
                    or r.get('verified_unrecoverable_within_this_window') is not True
                    or any(t.get('status') in ('queued','running') for t in observed)):
                    continue
                result[g]=dict(status=TECH_CLOSED,evidence_sha256=node['sha256'])
        except (KeyError,OSError,ValueError,TypeError):
            continue
    return result
