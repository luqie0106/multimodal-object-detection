"""Only two scoped side products; fixed native checkpoint and native100 stay primary."""
from pathlib import Path
import random,shutil,time,json
import torch
from dual_decode import from_existing_outputs
import resume_state as resume

def last_resume(a,x,deadline,model,opt,train_rows):
    from formal_transfer import write,sha,KERNEL_SHA
    p=a.out/'final-resume.pth';final=a.out/'final-native.pth'
    entry=Path(__file__).with_name('formal_transfer.py')
    try:
        if str(x['owner_approval'])!='Sentinel_904082f1b8948191b8000f3eeac7df89':raise ValueError('resume not scoped')
        if time.monotonic()+20>=deadline or shutil.disk_usage(a.out).free<1<<30:
            raise TimeoutError('leave already saved native terminal intact; not enough safe sidecar time/disk')
        from hashlib import sha256
        order=list(range(len(train_rows)));rng=random.Random(46+10);rng.shuffle(order)
        next_rows=[(train_rows[i]['id'],bool(rng.randrange(2))) for i in order]
        order_sha=sha256(json.dumps(next_rows,separators=(',',':')).encode()).hexdigest()
        meta=dict(official_parent_sha=x['parent_sha256'],training_labels_sha=x['fit_annotation_sha256'],
                  spec_sha=sha(a.permit),source_sha=sha(entry),kernel_sha=KERNEL_SHA['cubin'])
        clock=dict(epoch=11,global_updates=7000,next_microbatch=0,accumulation=2,microbatches_per_epoch=1400,max_updates=7000)
        sched=dict(policy_sha=sha(entry.with_name('transfer_profiles.py')),next_global_update=7000,
                   last_group_lrs=[g['lr'] for g in opt.param_groups])
        sampler=dict(seed=46,epoch_order_sha=order_sha,transform_sha=sha(entry))
        state=resume.pack(model,opt,meta,clock,sampler,sched,cuda=True)
        state['paired_native_sha256']=sha(final)
        state['completed_epoch']=10
        state['sampler_contract']='Python random.Random(46 + zero-based epoch): shuffle row indices, then one bool flip per ordered row; no worker randomness in data'
        state['scheduler_contract']='rate(global_update,7000,350), fixed optimizer group base LRs; closed original training clock'
        resume.atomic_save(state,p)
        used=sum(z.stat().st_size for z in a.out.rglob('*') if z.is_file())
        if used>2*(1<<30):raise ValueError('sidecar exceeds existing authorized total training disk')
        write(a.out/'resume-release.json',dict(outcome='RESUME_STATE_SEALED',sha256=sha(p),bytes=p.stat().st_size,
           epoch=10,updates=7000,native_sha256=state['paired_native_sha256'],gpu_resume_executed=False))
    except Exception as e:
        write(a.out/'resume-release.json',dict(outcome='RESUME_SIDECAR_STOP_NATIVE_KEPT',error=repr(e),gpu_resume_executed=False))


def export_image(head,features,meta):
    # The old simple_test called exactly head.forward once then get_bboxes.
    # Even if raw300 fails coverage, native100 still comes from that EXACT path.
    outputs=head(features,[meta])
    b,l=head.get_bboxes(*outputs,[meta],rescale=False,with_nms=head.test_cfg.get('nms') is not None)[0]
    try:
        from dual_decode import raw300
        if head.num_classes!=12 or not head.loss_cls.use_sigmoid or head.test_cfg.get('nms') is not None or head.test_cfg.get('score_thr',0)!=0:
            raise ValueError('unexpected original head contract')
        raw,q,c=raw300(outputs[0][-1,0],outputs[1][-1,0],meta['img_shape'][:2])
        # Serialize query identity with its class and coordinates, not a second vote.
        rows=[[int(k),*v,int(j)] for v,j,k in zip(raw.cpu().tolist(),q.cpu().tolist(),c.cpu().tolist())]
        return b,l,rows
    except ValueError:
        return b,l,None


def seal_raw(out,rows,endpoint_sha):
    from formal_transfer import write,sha
    p=out/'fusion-raw300.json'
    if len(rows)!=600 or any(x is None or len(x)!=300 for x in rows.values()):
        write(out/'raw300-release.json',dict(outcome='RAW300_IDENTITY_STOP_NATIVE_KEPT',
            legal_images=sum(x is not None and len(x)==300 for x in rows.values()),same_forward=True))
        return
    # Compact standalone JSON with a checked cap; never write 2 copies.
    import os
    payload=(json.dumps(dict(endpoint=endpoint_sha,coordinate_system='original-normalized-cxcywh',
                  row_format=['class','cx','cy','w','h','score','query'],rows=rows),separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(payload)>40_000_000:
        write(out/'raw300-release.json',dict(outcome='RAW300_DISK_STOP_NATIVE_KEPT',proposed_bytes=len(payload),same_forward=True));return
    tmp=p.with_suffix('.part')
    with tmp.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    write(out/'raw300-release.json',dict(outcome='RAW300_SEALED',sha256=sha(p),bytes=len(payload),same_forward=True,images=600,per_image=300))
