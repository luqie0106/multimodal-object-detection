def verified_r1_e7(record_sha=None):
    path=ROOT/'runs/ops/training-queue/l-e7-boundary-stop-20261219a'
    receipt=path/'e7-independent-cpu-readback.json'
    if record_sha is not None:assert F.digest(receipt)==record_sha
    v=read(receipt);src=path/'preserved-e7-compact.ckpt'
    assert v['outcome']=='E7_OWNER_STOP_AND_INDEPENDENT_CPU_TORCH_REOPEN_VERIFIED'
    assert v['old_run_release_sha256']==PREVIOUS_SHA and v['source_e6_sha256']==E6SHA
    assert v['expected_fitter_invocation']=='e72ebb87c02f4f8cb6600c1ddfe5c4d5'
    assert v['checkpoint']==str(src) and src==src.resolve(strict=True) and v['optimizer_slots_verified']==356
    assert v['bytes']==src.stat().st_size and v['inode']==src.stat().st_ino
    assert v['checkpoint_validation']['witness']['cursor']=={'update':4900,'next_epoch':8,'next_microbatch':0}
    assert v['checkpoint_validation']['sha256']==v['sha256'] and v['native_open_no_cuda'] is True
    assert v['final_drained']['actual_queue_release'] is True and v['found_complete_E8_checkpoint'] is False
    assert v['no_auto_resume'] is True
    assert not (ROOT/'runs/research'/PREVIOUS/'epoch-10/recovery-rolling/update-000000005600.seal.json').exists()
    return src,v

def read_last(p):return json.loads(p.read_text().splitlines()[-1])

def adoption(a):
    """Accept only the exact R1 migration or a separately signed future cold hold/fault."""
    hpath=RUN/'handoff-permit.json'
    assert F.digest(hpath)==a['handoff_permit_sha256']
    h=read(hpath)
    assert h['new_id']==ID and h['owner_activation']==a['owner_activation']
    assert h['owner_activation'] not in (a['auth'],BOUNDARY_AUTH,PREP_AUTH)
    assert HOLD.OWNER.fullmatch(h['owner_activation'])
    assert type(h['epoch']) is int and 6<=h['epoch']<24 and h['absolute_updates']==h['epoch']*700
    assert type(h['independent_preparation_cpu_s']) in (float,int)
    assert 0<=h['independent_preparation_cpu_s']<BUDGET['cpu_s']
    parent=h['old_id']
    work=ROOT/'runs/research'
    assert parent==PREVIOUS or HOLD.is_continuation_id(parent)
    assert parent!=ID
    prev=work/parent
    psha=F.digest(prev/'release.json')
    s=read(prev/'complete.json')
    assert F.digest(prev/'complete.json')==h['old_terminal_sha256']
    assert s['source_e6_sha256']==E6SHA and s['release_sha256']==psha and s['verified_gpu_release'] is True
    old_debit=HOLD.prior_debit(s,h['scope'])
    for k,value in old_debit.items():
        assert 0<value<=(BUDGET['cpu_s'] if k=='charged_cpu_s' else BUDGET['wall_s'])
        assert value==h['previous_cumulative'][k]
    q=read(QUEUE); stop=[t for t in q['tasks'] if t['spec']['id']==parent]
    assert len(stop)==1 and stop[0]['status'] in OLD_TERMINAL and stop[0]['release_proof']['safe'] is True
    if h['scope']=='L_OWNER_AUTHORIZED_EXACT_E6_NEW_CONTINUATION':
        assert parent==PREVIOUS and psha==PREVIOUS_SHA and h['epoch']==6
        assert h['compact_checkpoint']==str(E6.resolve(strict=True)) and h['compact_sha256']==E6SHA
        # Initial mode is eligible only if no live training in this lineage
        # ever executed an update. It cannot replay a progressed real run.
        assert not any(x.is_file() and x.stat().st_size for x in prev.glob('epoch-*/fit-attempt-*/progress.jsonl'))
        assert not any(x['spec']['id']!=ID and HOLD.is_continuation_id(x['spec']['id'])
                       and x.get('started') is not None for x in q['tasks'])
        source=E6.resolve(strict=True)
    elif h['scope']=='L_OWNER_AUTHORIZED_RESUME_FROM_RELEASED_R1_E7':
        assert parent==PREVIOUS and psha==PREVIOUS_SHA and h['epoch']==7
        assert stop[0]['task_outcome']=='INTERRUPTED_BY_PAUSE'
        assert h['prior_accounting_policy']=='E7_OWNER_STOP_CHARGE_ALL_MEASURED_GPU_LEASE_TO_TRAIN'
        assert h['owner_activation']!='Sentinel_bdab2ecef9708191bbb35d6c3a712ad2'
        rsha=h['owner_boundary_check_sha256'];assert HOLD.HEX64.fullmatch(rsha)
        source,official=verified_r1_e7(rsha)
        assert h['compact_checkpoint']==str(source) and h['compact_sha256']==official['sha256']
    elif h['scope']=='L_OWNER_APPROVED_RESUME_COLD_HANDOFF':
        assert parent==PREVIOUS and psha==PREVIOUS_SHA and h['epoch'] in (10,20)
        source=prev/f"epoch-{h['epoch']:02d}"/'train'/f"epoch-{h['epoch']:02d}-compact.ckpt"
        assert h['compact_checkpoint']==str(source.resolve(strict=True))
        later=prev/f"epoch-{20 if h['epoch']==10 else 24:02d}"
        assert not any((later/f'fit-attempt-{i}/progress.jsonl').is_file() for i in (0,1))
    else:
        assert h['scope']=='L_OWNER_AUTHORIZED_RESUME_FROM_SEALED_EPOCH_NO_TYPED_RETRY'
        assert HOLD.is_continuation_id(parent) and psha==h['old_release_sha256']
        assert read(prev/'release.json')['id']==parent
        assert h['owner_activation']!=read(prev/'release.json')['owner_activation']
        mode=h['source_disposition']
        if mode=='OWNER_HOLD':
            assert s['outcome']==HOLD.OUTCOME
            prior=s['owner_boundary']
            HOLD.require_existing_source(prior,h)
        else:
            assert mode=='FAULT_PRIOR_COMPLETE_ONLY' and s['outcome']=='EXTENSION_STOP'
            prior=s['last_complete_for_owner_recovery']
            assert prior['disposition']=='VERIFIED_LAST_COMPLETE_NOT_RESTARTED'
            assert all(prior[k]==h[x] for k,x in (('epoch','epoch'),('absolute_update','absolute_updates'),
                                ('checkpoint','compact_checkpoint'),('compact_sha256','compact_sha256')))
        source=Path(h['compact_checkpoint'])
        if h['epoch']==6:
            assert mode=='FAULT_PRIOR_COMPLETE_ONLY' and source==E6.resolve(strict=True) and h['compact_sha256']==E6SHA
        elif h['epoch']==7 and not HOLD.owned_compact(source,work):
            old_src,old_proof=verified_r1_e7()
            assert source==old_src and prior['compact_sha256']==h['compact_sha256']==old_proof['sha256']
        else:
            assert HOLD.owned_compact(source,work) and source.resolve(strict=True)==source
        assert source.stat().st_size==prior['checkpoint_bytes']
    assert h['compact_sha256']==F.digest(source)
    from verify_e6_source import pinned_read
    checkpoint,_,_=pinned_read(source,h['compact_sha256'])
    assert CT.boundary(checkpoint,F.config(),CT.proposed(),h['epoch']+1,E6SHA)['update_completed']==h['absolute_updates']
    del checkpoint
    h['adopted_prior_owner_or_fault']=parent!=PREVIOUS
    h['checked_history']=s.get('retained_milestones',{})
    h['prior_typed_retry_claimed']=bool(s.get('typed_retry_claimed_ever') or (prev/'typed-retry-claimed.json').exists())
    return prev,h

def check_continuation_order(q):
    assert not q['paused']
    me=[t for t in q['tasks'] if t['spec']['id']==ID]
    assert len(me)==1
    t=me[0]
    if 'logical_slot' in t:
        assert (t['logical_slot'],t['attempt_ordinal'],t['recovery_of'])==(168,ORDINAL,'astra-codino-l-e24-continue-20261218a')
    else:
        assert t['spec']['continuation_contract']==dict(ordinal=ORDINAL,scope='single-native-FIFO-cold-run')
        assert len(t['spec']['after'])==1
    assert t['status']=='running'
    assert q['release_fence']['id']==ID and q['release_fence']['gpu'] is True
    assert t['run_token']==q['release_fence']['token']==os.environ.get('MMD_QUEUE_RUN_TOKEN')
    assert HOLD.HEX32.fullmatch(t['run_token'])
    assert q['release_fence']['baseline']['gpu']['compute_apps']==[]
    return t
