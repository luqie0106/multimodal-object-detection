RECOVERED_MEDOID='p2-medoid-lb-realhs-20261218a-after-b-release'
OLD_TERMINAL={'done','failed','skipped','cancelled','interrupted','blocked'}

def verify_order(q,active):
    v=q['tasks']; slots=v[165:168]
    assert tuple(x['spec']['id'] for x in slots)==(PRED[0][1],PRED[1][1],ID.removesuffix('-order-r1'))
    assert all(x['status'] in OLD_TERMINAL for x in slots), 'older B/Medoid/L did not terminate'
    m=[p for p in v if p['spec']['id']==RECOVERED_MEDOID]
    ours=[p for p in v if p['spec']['id']==ID]
    if not active:
        assert q['paused'] and not m and not ours and not any(p['status']=='running' for p in v)
        return {'old_166':slots[0]['status'],'old_167':slots[1]['status'],'old_168':slots[2]['status']}
    assert not q['paused'] and len(m)==len(ours)==1
    med,me=m[0],ours[0]
    assert (med['recovery_of'],med['logical_slot'],med['attempt_ordinal'])==(PRED[1][1],167,1)
    assert (me['recovery_of'],me['logical_slot'],me['attempt_ordinal'])==(slots[2]['spec']['id'],168,1)
    assert [p['spec']['id'] for p in v if p['status']=='running']==[ID]
    assert med['status'] in OLD_TERMINAL and med.get('release_proof',{}).get('safe') is True, 'Medoid R1 release unproven'
    f=q['release_fence']
    assert f['id']==ID and f['gpu'] is True and f['baseline']['gpu']['compute_apps']==[]
    assert f['token']==os.environ.get('MMD_QUEUE_RUN_TOKEN')
    return me

def check_order(active):
    q=read(QUEUE)
    return verify_order(q,active)

def preflight(expected):
    a=identity_check(RUN/'release.json',expected)
    assert os.statvfs(RUN).f_bavail*os.statvfs(RUN).f_frsize>=(BUDGET['disk_bytes']+2*(1<<30))
    q=check_order(False)
    return dict(outcome='CPU_ONLY_RECOVERY_BUNDLE_VERIFIED_PAUSED',predecessor_history=q,id=ID,seal=expected,
                protected_e6_inode=E6.stat().st_ino,gpu_initialized=False,caps=a['resources'])
