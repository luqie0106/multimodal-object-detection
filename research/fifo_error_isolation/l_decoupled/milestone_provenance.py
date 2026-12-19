"""Select one exact native L training checkpoint, never fabricate segment completion."""
from dataclasses import asdict
import os
from pathlib import Path

import owner_epoch_hold as H
import recovery as R

SCOPE='swinl-milestone-provenance-v1'
SEGMENT='SEGMENT_TRAIN_COMPLETE'
FAULT='FAULT_PRIOR_COMPLETE_ONLY'
PROOF_NAMES={SEGMENT:'segment-terminal.json',H.OUTCOME:'owner-hold-authenticated.json',FAULT:'complete.json'}
KEY_EPOCHS=(10,20,24)

class BadProvenance(ValueError):
    """Local evidence reject. Does not imply running process release."""

def need(condition,message):
    if not condition:raise BadProvenance(message)

def canon(path):
    return path.is_absolute() and path.resolve(strict=True)==path

def cursor(e):
    return dict(update=e*700,next_epoch=e+1,next_microbatch=0)

def path_for(block,e):
    native=(block/'train').resolve(strict=True)
    return native/f'epoch-{e:02d}-compact.ckpt'

def verified_capsule(cap, *, work, block, epoch, checkpoint, compact_sha, digest, read):
    """Re-bind small proof at use time, before the evaluator can see images."""
    p=Path(checkpoint)
    need(cap['schema']==SCOPE and cap['epoch']==epoch and epoch in KEY_EPOCHS and cap['absolute_update']==epoch*700
         and cap['checkpoint']==str(p) and cap['compact_sha256']==compact_sha
         and H.HEX64.fullmatch(compact_sha) is not None and H.owned_compact(p,work)
         and canon(p) and p.parent.parent==block and p.name==f'epoch-{epoch:02d}-compact.ckpt',
         'normalized milestone identity changed')
    proof=Path(cap['proof'])
    kind=cap['kind']
    need(kind in PROOF_NAMES and proof.name==PROOF_NAMES[kind] and canon(proof)
         and proof.parent==(block.parent if kind==FAULT else p.parent)
         and H.HEX64.fullmatch(cap['proof_sha256']) is not None and digest(proof)==cap['proof_sha256'],
         'native proof changed or not allowed for this disposition')
    return read(proof)

def resolve_existing_epoch(*,work,block,epoch,checked,adopted,prior,
                           digest,read,open_checkpoint,parent_e6):
    """Inherited legacy producer, intentional hold, or signed released fault."""
    # Read only small already-signed ownership records. No opportunistic glob/closest model.
    if checked is not None and checked.get('provenance') is not None:
        q=checked['provenance']
        need(canon(block) and block.parent.parent==work and block.name==f'epoch-{epoch:02d}'
             and H.FAMILY.fullmatch(block.parent.name) is not None
             and (block==Path(q['origin_block']) or H.FAMILY.fullmatch(Path(q['origin_block']).parent.name)),
             'unsafe carried provenance block')
        origin=Path(q['origin_block'])
        need(origin.parent.parent==work and origin.name==block.name and canon(origin),'foreign original block')
        path=Path(q['checkpoint'])
        need(str(path)==checked['checkpoint'] and q['compact_sha256']==checked['compact_sha256'],
             'carried source differs from signed retained ledger')
        return authenticate(work=work,block=origin,epoch=epoch,path=path,digest=digest,read=read,
                      open_checkpoint=open_checkpoint,parent_e6=parent_e6,claimed=q)
    # A signed selected fault may predate train symlink. Use that pinned native path
    # even if a stray/misleading train link was created after the failed run.
    if (adopted.get('source_disposition')==FAULT and adopted['epoch']==epoch and block.parent==prior):
        q=read(prior/'complete.json')
        need(digest(prior/'complete.json')==adopted['old_terminal_sha256'],'signed fault terminal bytes changed')
        v=q['last_complete_for_owner_recovery']
        need(v['checkpoint']==adopted['compact_checkpoint'] and v['compact_sha256']==adopted['compact_sha256'],
             'fault source differs from signed cold handoff')
        return authenticate(work=work,block=block,epoch=epoch,path=Path(v['checkpoint']),digest=digest,
                      read=read,open_checkpoint=open_checkpoint,parent_e6=parent_e6,fault=q)
    p=path_for(block,epoch)
    if checked is not None:
        need(str(p)==checked['checkpoint'],'signed prior checkpoint resolved somewhere else')
    return authenticate(work=work,block=p.parent.parent,epoch=epoch,path=p,digest=digest,read=read,
            open_checkpoint=open_checkpoint,parent_e6=parent_e6,
            expected_sha=None if checked is None else checked['compact_sha256'])

def authenticate(*,work,block,epoch,path,digest,read,open_checkpoint,parent_e6,
                 fault=None,claimed=None,expected_sha=None):
    e=epoch;p=Path(path);at=p.parent
    need(e in KEY_EPOCHS and H.owned_compact(p,work) and canon(p) and block==at.parent
         and block.name==f'epoch-{e:02d}' and p.name==f'epoch-{e:02d}-compact.ckpt',
         'foreign endpoint path/epoch')
    if claimed is not None:
        value=verified_capsule(claimed,work=work,block=block,epoch=e,checkpoint=p,
                   compact_sha=claimed['compact_sha256'],digest=digest,read=read)
        if claimed['kind']==FAULT:fault=value
    if fault is not None:
        proof=block.parent/'complete.json'
        need(fault['outcome']=='EXTENSION_STOP' and fault['verified_gpu_release'] is True
             and fault['source_e6_sha256']==parent_e6 and fault['post_gpu']['compute_apps']==[]
             and fault['release_sha256']==digest(block.parent/'release.json'),
             'fault did not close with the original safe authenticated release')
        rec=fault['last_complete_for_owner_recovery']
        need(rec['disposition']=='VERIFIED_LAST_COMPLETE_NOT_RESTARTED' and rec['epoch']==e
             and rec['absolute_update']==e*700 and rec['checkpoint']==str(p)
             and rec['checkpoint_bytes']==p.stat().st_size and rec['no_auto_resume'] is True,
             'fault terminal does not identify this last complete native checkpoint')
        kind=FAULT;head=rec['compact_sha256'];w=rec['witness']
        # Exactly the native previously authenticated save. A failure while linking/publishing
        # is allowed; a marker from another attempt, epoch or payload is not.
        outcome=rec
    else:
        a=int(at.name[-1]);claim=read(block/f'attempt-{a}.claim.json')
        child=read(block/f'attempt-{a}.child.json');summary=read(block/'terminal.json')
        identity=R.Identity(**claim['run']);identity.check()
        normal=at/'segment-terminal.json'; hold=at/'owner-hold-authenticated.json'
        need(identity.run==f'{block.parent.name}-e{e}' and identity.updates==e*700
             and summary['run']==claim['run'] and summary['raw_exit_code']==summary['exit_code']==0
             and claim['attempt']==a and R.cleanup_ok(child) and child['accounting_complete'] is True,
             'no bound terminal attempt with safe release')
        need(normal.is_file()!=hold.is_file(),'ambiguous or missing worker disposition')
        if normal.is_file():
            kind=SEGMENT;proof=normal
            rec=read(proof); head=rec['boundary_state_sha256']
            done=read(at/'complete-authenticated.json')
            need(summary['outcome']=='COMPLETE' and R.classify(identity,claim,child,None,done)=='COMPLETE'
                 and rec['status']==SEGMENT and rec['epoch']==e and rec['absolute_updates']==e*700
                 and done['artifact_sha256']==head,'segment completion is not the exact sealed worker artifact')
        else:
            kind=H.OUTCOME;proof=hold
            rec=read(proof);head=rec['compact_sha256']
            req=H.read_request(block.parent/'owner-epoch-hold.json')
            need(summary['outcome']==kind and R.classify(identity,claim,child,None,rec)==kind
                 and rec['epoch']==e and rec['checkpoint']==str(p) and rec['checkpoint_bytes']==p.stat().st_size
                 and req is not None and req==(rec['request'],rec['request_sha256'])
                 and rec['request']['task_id']==block.parent.name and rec['request']['target_epoch']==e
                 and rec['request']['recipe_sha256']==identity.recipe_sha256,
                 'owner hold is not the exact requested sealed/normal-exit worker boundary')
        outcome=rec
    marker=block/'recovery-rolling'/f'update-{e*700:012d}.seal.json'
    s=read(marker)
    if fault is None:w=rec.get('witness',s['witness'])
    need(w['cursor']==cursor(e) and w['pending_accumulation']==0 and w['identity']['run']==f'{block.parent.name}-e{e}'
         and w['identity']['updates']==e*700 and set(w['state_sha256'])==R.CORE_FIELDS and
         H.HEX64.fullmatch(head) is not None and s['sha256']==head and s['witness']==w and s['bytes']==p.stat().st_size
         and s['payload']==marker.name.removesuffix('.seal.json')+'.ckpt'
         and os.path.samefile(p,marker.parent/s['payload']) and canon(proof)
         and (expected_sha is None or expected_sha==head),'missing exact epoch marker, signed hash or resume witness')
    if fault is None:
        need(w['identity']==asdict(identity),'marker belongs to a different native invocation/recipe')
    elif claimed is None or claimed['kind']==FAULT:
        rel=read(block.parent/'release.json')
        need(rel['id']==block.parent.name and w['identity']['recipe_sha256']==fault['release_sha256'],
             'fault marker recipe or run is not the authenticated closed release')
    # Real descriptor-pinned Torch validation: caller's native inspector checks
    # complete optimizer/cursor/LR/RNG/model data, not just echoed JSON.
    diag=open_checkpoint(p,head,w['identity'])
    need(diag==w,'independent optimizer/scheduler/RNG/sampler/model readback must match exact witness')
    cap=dict(schema=SCOPE,kind=kind,epoch=e,absolute_update=e*700,checkpoint=str(p),compact_sha256=head,
         proof=str(proof),proof_sha256=digest(proof),origin_block=str(block))
    need(claimed is None or claimed==cap,'normalized proof no longer reproduces signed inherited provenance')
    return p,head,outcome,cap

def retained_export_origin(current, archived, digest):
    # Even if final bookkeeping failed, never let a later run silently repeat
    # an already attempted native evaluation. Do not hide unknown historical
    # source under a new success marker.
    names=('gpu-complete.json','export-permit.json','export')
    d=current if any((current/name).exists() for name in names) else archived()
    if not any((d/name).exists() for name in names):return None
    content=d/'gpu-complete.json'
    return dict(block=str(d),gpu_complete_sha256=digest(content) if content.is_file() else None)
