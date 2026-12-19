    def archived_epoch(e):
        x=retained['checked_history'].get(str(e))
        if x is None:return prior/f'epoch-{e:02d}'
        d=Path(x['block'])
        assert d.is_absolute() and d.is_dir() and d==d.resolve(strict=True)
        assert d.parent.parent==RUN.parent and d.name==f'epoch-{e:02d}'
        assert HOLD.FAMILY.fullmatch(d.parent.name) and d.parent!=RUN
        proof=d/'training-handoff.json'
        if x['handoff_sha256'] is not None:
            assert F.digest(proof)==x['handoff_sha256']
        return d

    def read_existing_epoch(e):
        old_block=archived_epoch(e)
        native=(old_block/'train').resolve(strict=True)
        path=native/f'epoch-{e:02d}-compact.ckpt'
        assert HOLD.owned_compact(path,RUN.parent)
        old_term=native/'segment-terminal.json'
        if old_term.is_file():
            s=read(old_term)
            assert s['status']=='SEGMENT_TRAIN_COMPLETE'
            assert s['epoch']==e and s['absolute_updates']==e*700
            d=s['boundary_state_sha256']
        else:
            s=read(native/'owner-hold-authenticated.json')
            assert s['outcome']==HOLD.OUTCOME and s['checkpoint']==str(path)
            assert s['epoch']==e and s['absolute_update']==e*700
            d=s['compact_sha256']
        x=retained['checked_history'].get(str(e))
        if x is not None:
            assert d==x['compact_sha256'] and Path(x['checkpoint'])==path
        # The native inspector uses the same descriptor as the immutable SHA.
        from verify_e6_source import pinned_read
        d_,again,_=pinned_read(path,d)
        assert again==d
        CT.boundary(d_,F.config(),CT.proposed(),e+1,E6SHA)
        del d_
        block=RUN/f'epoch-{e:02d}';block.mkdir(mode=0o700)
        (block/'train').symlink_to(native)
        return block,path,d,s

    def verify_full(e,block,compact,digest,source=None):
        d=source or block/'published'
        proof=block/'independent-weights-verification.json'
        def argv(s):
            return [PY,'-Bu',D/'verify_full_milestone.py',d,e,E6SHA,compact,digest,proof]
        def ok(z):
            v=read(proof)
            return (v['outcome']=='INDEPENDENT_MILESTONE_BYTES_AND_CPU_OPEN_VERIFIED' and
                 v['epoch']==e and v['source_sha256']==digest and v['parent_e6']==E6SHA and
                 v['full_vs_inference_bits_equal'] is v['full_vs_compact_active_bits_equal'] is True and
                 all((d/r['name']).stat().st_size==r['bytes'] for r in v['files'].values()))
        t=phase(f'mmd-{ID}-e{e}-verify.service',min(150,BUDGET['train_s']-train_s-12),argv,ok,cuda=False,mode='publish')
        if not t['completion_artifact_verified']:raise REC.Blocked('independent publish bytes/open not verified')
        return read(proof)

    def publish_and_verify(e,block,path,d):
        old_pub=archived_epoch(e)/'published'
        if e<=retained['epoch'] and (old_pub/'progress.jsonl').is_file():
            try:p=read_last(old_pub/'progress.jsonl')
            except (IndexError,ValueError):p={}
            if p.get('kind')=='CPU_MILESTONE_PUBLISH_COMPLETE':
                v=verify_full(e,block,path,d,old_pub)
                (block/'published').symlink_to(old_pub.resolve(strict=True))
                return v
        publish_epoch(e,block,path,d)
        return verify_full(e,block,path,d)

    def archived_eval(e):
        h=retained['checked_history'].get(str(e),{}).get('evaluation_origin')
        if h is None:return archived_epoch(e)
        p=Path(h['block'])
        assert p.parent.parent==RUN.parent and p==p.resolve(strict=True) and p.name==f'epoch-{e:02d}'
        assert HOLD.FAMILY.fullmatch(p.parent.name) and p.parent!=RUN
        if h['gpu_complete_sha256'] is not None:
            assert F.digest(p/'gpu-complete.json')==h['gpu_complete_sha256']
        else:
            assert any((p/f).exists() for f in ('export-permit.json','export'))
        return p

    def old_eval(e,block,digest):
        p=archived_eval(e)
        if e>retained['epoch']:return None
        if (p/'gpu-complete.json').is_file():
            s=read(p/'gpu-complete.json')
            b=read(p/'export/dual-bank-export.json')
            assert (s['safe_gpu_handoff'] is True and s['epoch']==e and b['checkpoint_sha256']==digest and
                    b['model_forwards']==b['images']==600 and
                    F.digest(p/'export/dual-bank-export.json')==s['export_proof'])
            for k,n in (('native_top100_sha256','native-top100.jsonl'),('raw_top300_sha256','raw-top300.jsonl')):
                assert b[k]==F.digest(p/'export'/n)
            (block/'export').symlink_to(p/'export')
            REC.publish(block/'gpu-complete.json',dict(s,reused_prior=True))
            return b|{'origin':'VERIFIED_PRIOR_EXPORT_NO_NEW_FORWARD'}
        if any((p/f).exists() for f in ('export-permit.json','export')):
            return dict(outcome='PRIOR_EVAL_ATTEMPT_UNSEALED_NO_AUTOMATIC_RETRY',epoch=e)
        return None

    failure=None;trainings={};evals={};training_complete=False;owner_boundary=None
    try:
        with old.shared.one_recovery_lease():
            for pin in read(D/'base/asset-pins.json')['files']:
                x=ROOT/pin['path']
                if x.stat().st_size<32*(1<<20):assert F.digest(x)==pin['sha256']
                elif 'size' in pin:assert x.stat().st_size==pin['size']
            for e in (10,20):
                if e>retained['epoch']:break
                block,path,d,train_receipt=read_existing_epoch(e)
                milestones[e]={'training':train_receipt,'published':publish_and_verify(e,block,path,d)}
                trainings[e]=(block,path,d)
            source,digest=Path(retained['compact_checkpoint']),retained['compact_sha256']
            if retained['epoch'] in trainings:
                assert digest==trainings[retained['epoch']][2] and source==trainings[retained['epoch']][1]
            segs={10:'7-10',20:'11-20',24:'21-24'}
            def finish_one(end):
                nonlocal source,digest
                safety()
                try:block,source,digest,note=fit_segment(segs[end],source,digest)
                except HOLD.CompletedHold as stop:
                    x=stop.receipt;e=x['epoch']
                    if e in (10,20,24):
                        assert e==end
                        cp=Path(x['checkpoint']);d=x['compact_sha256'];b=RUN/f'epoch-{e:02d}'
                        if not (b/'train').is_symlink():(b/'train').symlink_to(cp.parent)
                        trainings[e]=(b,cp,d)
                        milestones[e]={'training':x}
                        try:milestones[e]['published']=publish_and_verify(e,b,cp,d)
                        except Exception as error:milestones[e]['publish_error_preserved_compact']=repr(error)
                    raise
                milestones[end]={'training':note}
                trainings[end]=(block,source,digest)
                milestones[end]['published']=publish_and_verify(end,block,source,digest)
                REC.publish(block/'training-handoff.json',dict(epoch=end,compact_sha256=digest,
                           published_sha256=F.digest(block/'independent-weights-verification.json'),
                           scope='TRAINING_COMPLETE_INDEPENDENT_OF_H600'))
                return trainings[end]
            def after_training(artifacts):
                nonlocal training_complete
                training_complete=set(artifacts)=={10,20,24}
                assert training_complete
                REC.publish(RUN/'training-complete.json',dict(outcome='E24_COMPLETE_REMAINING_EVALS_SEPARATE',
                    milestones={str(e):F.digest(b/'independent-weights-verification.json') for e,(b,_,_) in artifacts.items()}))
            def evaluate_one(e,triple):
                block,path,d=triple
                inherited=old_eval(e,block,d)
                if inherited is not None:v=inherited
                else:
                    if not (RUN/'h600-images-only.json').exists():
                        try:REC.publish(RUN/'h600-images-only.json',image_manifest())
                        except Exception as err:
                            current=old.gpu_snapshot()
                            if not old.healthy_again(idle,current):raise
                            raise ReleasedEvaluationError(e,dict(physically_released=True,
                                accounting_complete=True,mode='BEFORE_ANY_EVALUATION_PROCESS',gpu_after=current),repr(err))
                    v=export_epoch(e,block,path,d)
                evals[e]=v
                if (block/'gpu-complete.json').exists():milestones[e]['candidates']=v
                return v
            def failed_eval(v):
                e=v['epoch'];evals[e]=v
                REC.publish(trainings[e][0]/'evaluation-failed-released.json',v)
            # The same sequencing function exercised in CPU regression:
            # all training and independent verifications precede evaluations.
            dispatch_training_then_evals([e for e in segs if e>retained['epoch']],trainings,
                  finish_one,evaluate_one,save_failure=failed_eval,after_training=after_training)
    except HOLD.CompletedHold as stop:
        owner_boundary=stop.receipt
    except Exception as exc:
        failure=repr(exc)
    retained_milestones={}
    for e,(b,cp,d) in trainings.items():
        f=b/'training-handoff.json'
        ev=b if (b/'gpu-complete.json').is_file() else archived_eval(e)
        if any((ev/k).exists() for k in ('gpu-complete.json','export-permit.json','export')):
            link=dict(block=str(ev),gpu_complete_sha256=F.digest(ev/'gpu-complete.json') if (ev/'gpu-complete.json').is_file() else None)
        else:link=None
        retained_milestones[str(e)]=dict(block=str(b),checkpoint=str(cp),compact_sha256=d,
                           handoff_sha256=F.digest(f) if f.is_file() else None,evaluation_origin=link)
