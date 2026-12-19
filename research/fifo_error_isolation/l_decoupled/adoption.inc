def read_last(p):return json.loads(p.read_text().splitlines()[-1])

def adoption(a):
    """R2 launch remains impossible until separately passed authentic handoff."""
    hpath=RUN/'handoff-permit.json'
    assert F.digest(hpath)==a['handoff_permit_sha256']
    h=read(hpath)
    assert h['scope']=='L_OWNER_APPROVED_RESUME_COLD_HANDOFF' and h['old_id']==PREVIOUS
    assert h['new_id']==ID and h['owner_activation']==a['owner_activation']
    assert h['owner_activation'] not in (a['auth'],BOUNDARY_AUTH,PREP_AUTH)
    assert h['epoch'] in (10,20) and h['absolute_updates']==h['epoch']*700
    prev=ROOT/'runs/research'/PREVIOUS
    assert F.digest(prev/'release.json')==PREVIOUS_SHA
    assert F.digest(prev/'complete.json')==h['old_terminal_sha256']
    s=read(prev/'complete.json')
    assert s['source_e6_sha256']==E6SHA and s['release_sha256']==PREVIOUS_SHA and s['verified_gpu_release']
    for k in ('charged_wall_s','charged_train_and_publisher_gpu_lock_s','charged_cpu_s'):
        assert 0<s[k]<=(BUDGET['cpu_s'] if k=='charged_cpu_s' else BUDGET['wall_s'])
        assert s[k]==h['previous_cumulative'][k]
    a10=prev/'epoch-10'
    source=prev/f"epoch-{h['epoch']:02d}"/'train'/f"epoch-{h['epoch']:02d}-compact.ckpt"
    assert h['compact_checkpoint']==str(source.resolve(strict=True))
    assert h['compact_sha256']==F.digest(source)
    later=prev/f"epoch-{20 if h['epoch']==10 else 24:02d}"
    # No loss of genuine prior progress is hidden behind a source reset.
    assert not any((later/f'fit-attempt-{i}/progress.jsonl').is_file() for i in (0,1))
    q=read(QUEUE)
    stop=[t for t in q['tasks'] if t['spec']['id']==PREVIOUS]
    assert len(stop)==1 and stop[0]['status'] in OLD_TERMINAL and stop[0]['release_proof']['safe'] is True
    return prev,h

def check_continuation_order(q):
    assert not q['paused']
    me=[t for t in q['tasks'] if t['spec']['id']==ID]
    assert len(me)==1
    t=me[0]
    assert (t['logical_slot'],t['attempt_ordinal'],t['recovery_of'])==(168,2,'astra-codino-l-e24-continue-20261218a')
    assert t['status']=='running'
    assert q['release_fence']['id']==ID and q['release_fence']['gpu'] is True
    assert q['release_fence']['token']==os.environ.get('MMD_QUEUE_RUN_TOKEN')
    assert q['release_fence']['baseline']['gpu']['compute_apps']==[]
    return t
