    def read_existing_epoch(e):
        old_block=prior/f'epoch-{e:02d}'
        native=(old_block/'train').resolve(strict=True)
        assert old_block in native.parents
        s=read(native/'segment-terminal.json')
        assert s['epoch']==e and s['absolute_updates']==e*700
        path=native/f'epoch-{e:02d}-compact.ckpt';d=s['boundary_state_sha256']
        assert F.digest(path)==d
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
        old_pub=prior/f'epoch-{e:02d}'/'published'
        if e<=retained['epoch'] and (old_pub/'progress.jsonl').is_file():
            try:p=read_last(old_pub/'progress.jsonl')
            except (IndexError,ValueError):p={}
            if p.get('kind')=='CPU_MILESTONE_PUBLISH_COMPLETE':
                return verify_full(e,block,path,d,old_pub)
        publish_epoch(e,block,path,d)
        return verify_full(e,block,path,d)

    def old_eval(e,block,digest):
        p=prior/f'epoch-{e:02d}'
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

    failure=None;trainings={};evals={};training_complete=False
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
            assert retained['compact_sha256']==trainings[retained['epoch']][2]
            source,digest=trainings[retained['epoch']][1:]
            segs={20:'11-20',24:'21-24'}
            def finish_one(end):
                nonlocal source,digest
                safety()
                block,source,digest,note=fit_segment(segs[end],source,digest)
                milestones[end]={'training':note}
                milestones[end]['published']=publish_and_verify(end,block,source,digest)
                trainings[end]=(block,source,digest)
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
                    if not (RUN/'h600-images-only.json').exists():REC.publish(RUN/'h600-images-only.json',image_manifest())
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
    except Exception as exc:
        failure=repr(exc)
