"""Separate CUDA-hidden reader: exact signed E10 and one real produced E20."""
import json
import os
from pathlib import Path
import random
import sys
import time

import b50_guard as G
from b50_continue import fraction, tick, validate_rolling

E10='e9d4e5d0e67c7fa5710a42e438696abe5dbf9229d83270cfc5f4c6ddeafb89d5'
E10N='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
E10_RELEASE='c3aecdfa3622784bf5bd24a847d85c8f2c019ba77d8748e9100877288439e5a3'
NATIVE_BYTES=504441400
RESUME_BYTES=765323445

def exact_base():
    base=G.B/'fit'
    G.check(G.B/'fit-release.json',E10_RELEASE)
    release=G.read(base/'resume-release.json')
    if (release['outcome']!='RESUME_STATE_SEALED' or release['epoch']!=10 or release['updates']!=7000
        or release['sha256']!=E10 or release['native_sha256']!=E10N
        or (base/'final-resume.pth').stat().st_size!=RESUME_BYTES
        or (base/'final-native.pth').stat().st_size!=NATIVE_BYTES):
        raise ValueError('not the independently reviewed latest formal E10')
    return base

def load_cpu(torch,p):
    if p.is_symlink() or not p.is_file():
        raise ValueError('must be a regular sealed checkpoint')
    return torch.load(p,map_location='cpu',weights_only=True,mmap=True)

def e10_meta(torch, *, verify_bytes):
    base=exact_base()
    if verify_bytes:
        G.check(base/'final-resume.pth',E10);G.check(base/'final-native.pth',E10N)
    d=load_cpu(torch,base/'final-resume.pth');w=load_cpu(torch,base/'final-native.pth')
    if (d['clock']!=G.legacy_clock() or d['completed_epoch']!=10
        or d['paired_native_sha256']!=E10N or len(w)!=713 or len(d['optimizer']['state'])!=386
        or len(d['group_names'])!=6 or d['scheduler']['next_global_update']!=7000):
        raise ValueError('wrong actual E10 shapes/clock/model')
    G.check_rng_layout(d['rng'])
    if {v['step'].item() for v in d['optimizer']['state'].values()}!={7000}:
        raise ValueError('actual E10 moment ages differ')
    return d,w

def metadata_only():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('explicit CPU')
    import torch
    torch.set_num_threads(1)
    d,w=e10_meta(torch,verify_bytes=False)
    return dict(outcome='ACTUAL_E10_MMAP_NATIVE_SCHEMA_NO_WEIGHT_REHASH',
         e10_sha256=E10,native_sha256=E10N,cpu_only=not torch.cuda.is_initialized(),
         tensor_count=len(w),adam_states=len(d['optimizer']['state']),groups=len(d['group_names']),
         clock=d['clock'],saved_lr=d['scheduler']['last_group_lrs'],
         torch=torch.__version__,no_h600=True)

def old_boundaries(torch, *, verify_bytes=True):
    d,w=e10_meta(torch,verify_bytes=verify_bytes)
    ft,rb,tp,rs=G.use_original()
    bm=G.Terminal(G.B/'fit/final-native.pth',G.B/'fit/final-resume.pth',G.B/'fit-release.json',G.B/'fit/finished.json',
              G.read(G.B/'fit/resume-release.json'),G.read(G.B/'fit.permit.json'))
    rows=ft.legal_rows(False)
    G.legacy_state_contract(bm,d,rows)
    return d,w,rows,rs

def signed_fit_inputs(p):
    from b50_e20_authority import BLOCK, resolve_release
    q=resolve_release()
    if p!=G.read(G.check(BLOCK/'fit.permit.json',q['fit_permit_sha256'])) or p['owner_approval']!=q['owner']:
        raise ValueError('reader requires exact separately prepared fit permit')
    return q

def audit(phase):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('real independent isolated CPU process required')
    from b50_e20_authority import BLOCK
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ftpermit=G.read(BLOCK/'fit.permit.json')
    q=signed_fit_inputs(ftpermit)
    if phase=='prior':
        d,w,rows,rs=old_boundaries(torch,verify_bytes=True)
        o='E10_ACTUAL_INDEPENDENT_PRIOR_PASS';resume=E10
        epoch=ftpermit['prior_epoch']
        if epoch>10:
            from b50_continue import latest_payload
            ident=dict(official_parent_sha=d['identity']['official_parent_sha'],training_labels_sha=d['identity']['training_labels_sha'],
               spec_sha=ftpermit['continuation_protocol_sha256'],source_sha=q['runner_sha256'],kernel_sha=G.B_KERNEL)
            d,_,legacy=latest_payload(ftpermit,None,None,ident,rows,rs)
            if legacy:raise ValueError('no direct reset to E10 after a prior epoch')
            o='SEALED_ROLLING_PRIOR_PASS';resume=ftpermit['prior_checkpoint_sha256']
        if torch.cuda.is_initialized():raise ValueError('unexpected CUDA initialization')
        tick(BLOCK/'prior-readback.json',dict(outcome=o,owner=q['owner'],
            resume_sha256=resume,native_sha256=E10N,fit_permit_sha256=q['fit_permit_sha256'],
            adam_states=len(d['optimizer']['state']),tensor_count=len(w),clock=d['clock'],
            next_train_order_sha256=G.order_digest(rows,epoch+1),native_cpu_invocation=os.environ['INVOCATION_ID']))
        return
    if phase!='milestone':raise ValueError('only E10 prior or actual E20 independent readback')
    t=time.monotonic()
    outer=G.read(BLOCK/'fit-release.json')
    if (outer['outcome']!='B50_EXACT_BLOCK_AND_SAFE_RELEASE' or outer['gpu_released'] is not True
        or outer['epoch']!=20 or outer['updates']!=14000 or outer['exit_code']!=0):
        raise ValueError('no real fit terminal and GPU release')
    case=BLOCK/'fit/epoch-20'; mp=G.check(case/'manifest.json',outer['milestone_sha256']); m=G.read(mp)
    if (m['completed_epoch']!=20 or m['updates']!=14000 or m['previous_checkpoint']!=ftpermit['prior_checkpoint_sha256']
        or m['scope']!='SAME_FROZEN_STAGES_REAL_RESUME'
        or m['ckpt_bytes']!=(case/'resume-full.ckpt').stat().st_size
        or m['pth_bytes']!=(case/'native.pth').stat().st_size):
        raise ValueError('wrong actual checkpoint ancestry or sizes')
    global_latest=BLOCK/'fit/latest.ckpt'
    if not global_latest.is_file() or not os.path.samefile(global_latest,case/'resume-full.ckpt'):
        raise ValueError('final verified rolling checkpoint is not the immutable endpoint inode')
    qpat=G.check(case/'resume-full.ckpt',m['ckpt_sha256']); npat=G.check(case/'native.pth',m['pth_sha256'])
    st=load_cpu(torch,qpat); nw=load_cpu(torch,npat)
    d,old,rows,rs=old_boundaries(torch,verify_bytes=False)
    ident=dict(official_parent_sha=d['identity']['official_parent_sha'],training_labels_sha=d['identity']['training_labels_sha'],
              spec_sha=ftpermit['continuation_protocol_sha256'],source_sha=q['runner_sha256'],
              kernel_sha=G.B_KERNEL)
    # In addition to digest readback, independently bind schema/weights to the
    # old known-good native E10, optimizer slots AND the fixed absolute clock.
    validate_rolling(st,ident,20,rows,G.sha(G.B/'code/formal_transfer.py'))
    if (st['rolling']['kind']!='full_final_endpoint' or st['source_checkpoint_sha256']!=ftpermit['prior_checkpoint_sha256']
        or st['frozen_fingerprint']!=d['frozen_fingerprint'] or st['group_names']!=d['group_names']
        or set(st['buffer_names'])!=set(d['buffers'])
        or set(st['model_full'])!=set(nw) or set(nw)!=set(old)):
        raise ValueError('independent model/frozen/group structure mismatch')
    active={n for group in st['group_names'] for n in group}
    frozen=set(old)-active-set(d['buffers'])
    if len(nw)!=713 or not frozen:
        raise ValueError('wrong native state inventory')
    changed=0
    for n,e in old.items():
        v=nw[n];s=st['model_full'][n]
        if v.shape!=e.shape or v.dtype!=e.dtype or not G.tensor_bytes_equal(v,s):
            raise ValueError('actual inference weights differ from full resume or pinned native schema')
        if n in frozen and not G.tensor_bytes_equal(v,e):
            raise ValueError('excluded frozen tensor changed')
        if n in active and not G.tensor_bytes_equal(v,e):changed+=1
    if not changed:raise ValueError('native output is still the E10 parameter values')
    og=d['optimizer'];ng=st['optimizer']
    if set(ng['state'])!=set(og['state']) or len(ng['state'])!=386:
        raise ValueError('state slot identity no longer matches E10')
    ages=[]
    for k,v in ng['state'].items():
        t=v['step'].item()
        if not 7000<t<=14000 or int(t)!=t:
            raise ValueError('invalid advancing AdamW age')
        ages.append(int(t))
        if any(v[n].shape!=og['state'][k][n].shape or v[n].dtype!=og['state'][k][n].dtype for n in ('exp_avg','exp_avg_sq')):
            raise ValueError('actual AdamW shapes/dtypes changed')
    if max(ages)!=14000:
        raise ValueError('not the absolute E20 optimizer endpoint')
    saved=[g['lr'] for g in ng['param_groups']]
    if len(saved)!=6 or saved!=[g['initial_lr']*fraction(13999) for g in og['param_groups']]:
        raise ValueError('original six-group rate continuity broken')
    for before,after in zip(og['param_groups'],ng['param_groups']):
        if {k:v for k,v in before.items() if k!='lr'}!={k:v for k,v in after.items() if k!='lr'}:
            raise ValueError('unexpected optimizer configuration or grouping change')
    random.Random().setstate(st['rng']['python'])
    n=st['rng']['numpy']
    rs.np.random.RandomState().set_state((n[0],rs.np.asarray(n[1],dtype=rs.np.uint32),*n[2:]))
    torch.Generator(device='cpu').set_state(st['rng']['cpu'])
    if torch.cuda.is_initialized():raise ValueError('independent reader initialized GPU')
    tick(BLOCK/'independent-e20-readback.json',dict(outcome='E20_INDEPENDENT_REAL_CPU_MODEL_AND_STATE_PASS',
         owner=q['owner'],fit_release_sha256=G.sha(BLOCK/'fit-release.json'),manifest_sha256=G.sha(mp),
         native_sha256=G.sha(npat),resume_sha256=G.sha(qpat),native_tensors=len(nw),frozen_tensors=len(frozen),
         active_tensors_changed=changed,optimizer_states=len(ages),min_adam_step=min(ages),max_adam_step=max(ages),
         group_lrs=saved,next_global_update=st['scheduler']['next_global_update'],next_sampler=st['sampler'],
         source_pin=G.sha(Path(__file__)),wall_seconds=time.monotonic()-t,
         native_cpu_invocation=os.environ['INVOCATION_ID'],h600_read=False,test1000_read=False))

if __name__=='__main__':
    if sys.argv[1:]==['metadata-only']:print(json.dumps(metadata_only(),indent=2))
    elif len(sys.argv)==2:audit(sys.argv[1])
    else:raise SystemExit('only metadata-only/prior/milestone')
