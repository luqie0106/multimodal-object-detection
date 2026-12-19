"""Verify the current owner's stop permit, native independent readback and FIFO drain."""
import hashlib,json,re,stat
from pathlib import Path

def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(z):return hashlib.sha256(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def req(test,reason):
    if not test:raise ValueError(reason)

def verify(root,authority,handoff,state):
    # Authority is pinned by ready.json, and is itself pinned to the actual
    # owner-watcher permit. When the user changes their mind, re-freeze these
    # metadata pins, not the feature extraction or scientific controls.
    a=load(authority);e=load(handoff)
    req(e['boundary_authority_sha256']==sha(authority),'not the selected owner boundary')
    ep=a['epoch'];step=a['absolute_updates'];run=a['prior_task']
    req(type(ep) is int and ep>0 and type(step) is int and step==ep*700,'invalid boundary clock')
    stop=root/a['watch_dir'];recipe=root/'runs/research'/run/'release.json'
    req(sha(recipe)==a['old_release_sha256'],'original L release manifest mismatch')
    permit=stop/'permit.json'
    req(sha(permit)==a['native_stop_permit_sha256'],'stop permit changed')
    p=load(permit)
    req((p['owner_authorization'],p['target'],p['epoch'],p['update'],p['recipe_sha256'])==
        (a['approval'],run,ep,step,a['old_release_sha256']),'latest owner permit does not match authority')
    req(sha(stop/f'verify_e{ep}_after_pause.py')==p['independent_reader_sha256'],'independent verifier source mismatch')
    w=stop/'terminal.json';n=stop/f'e{ep}-independent-cpu-readback.json'
    req(e['native_watcher_terminal_sha256']==sha(w) and e['independent_readback_sha256']==sha(n),
        'coordinator has not pinned the watcher and independent receipts')
    q=load(w);r=load(n)
    req(q['outcome']==f'E{ep}_COMPACT_VERIFIED_NATIVE_PAUSE_REQUESTED_PENDING_DRAIN'
      and q['no_auto_resume'] is True,'invalid original watcher receipt')
    v=q['verification']
    checkpoint=stop/f'preserved-e{ep}-compact.ckpt'
    req((v['approval'],v['epoch'],v['step'],v['next_epoch'],Path(v['checkpoint']))==
        (a['approval'],ep,step,ep+1,checkpoint),'watcher verified different checkpoint')
    req(r['outcome']==f'E{ep}_OWNER_STOP_AND_INDEPENDENT_CPU_TORCH_REOPEN_VERIFIED' and
        r['native_open_no_cuda'] is True and r['no_auto_resume'] is True and
        r[f'found_complete_E{ep+1}_checkpoint'] is False,
        'independent exact epoch/no-CUDA/no-later-seal proof missing')
    req(r['old_run_release_sha256']==a['old_release_sha256'] and
        r['expected_fitter_invocation']==a['fitter_invocation'] and r['optimizer_slots_verified']==356,
        'independent readback model/optimizer/invocation provenance not equal')
    c=checkpoint.stat(follow_symlinks=False)
    req(stat.S_ISREG(c.st_mode) and Path(r['checkpoint'])==checkpoint and
        (r['inode'],r['bytes'],r['sha256'])==(c.st_ino,c.st_size,v['sha256']) and
        r['bytes']==v['bytes'] and r['inode']==v['inode'] and
        re.fullmatch(r'[0-9a-f]{64}',r['sha256']) is not None,
        'checkpoint identity/size no longer matches successful independent open')
    t=r['checkpoint_validation'];wit=t['witness'];cursor=wit['cursor']
    req((t['sha256'],t['bytes'])==(r['sha256'],r['bytes']) and
        cursor=={'update':step,'next_epoch':ep+1,'next_microbatch':0} and wit['pending_accumulation']==0 and
        all(re.fullmatch(r'[0-9a-f]{64}',wit['state_sha256'][k])
            for k in ('model','optimizer','scheduler','sampler','rng')),
        'independent state clock or serialized training continuity mismatch')
    tail=r[f'unsealed_E{ep+1}_completed_updates_seen_in_log']
    req(type(tail) is int and 0<=tail and tail+1<=p['maximum_discarded_unsealed_updates'] and
        r['last_durable_progress_update']==step+tail,
        'unsaved tail outside owner-approved bound; cannot promote a later epoch')
    g=r['final_drained'];fit=g['fitter']
    req(g['actual_queue_release'] is True and g['driver_idle_mib']<=172 and
        fit['MainPID']==fit['ControlPID']=='0' and
        fit['InvocationID'] in ('','0'*32,a['fitter_invocation']) and
        (fit['ActiveState'] in ('inactive','failed') or fit['SubState']=='exited'),
        'predecessor actual fitter/GPU release unproven')
    prior=[x for x in state['tasks'] if x['spec']['id']==run]
    req(len(prior)==1 and prior[0].get('pid') is None and prior[0]['status'] in ('done','failed','interrupted','skipped'),
        'original L not terminal in actual FIFO')
    proof=prior[0]['release_proof']
    req(proof['safe'] is True and not proof['gpu']['compute_apps'] and e['fifo_release_proof_sha256']==canonical(proof),
        'FIFO resource release receipt is missing, changed or failed')
    return dict(epoch=ep,absolute_updates=step,owner_authorization=a['approval'],
                independent_sha256=e['independent_readback_sha256'],compact_sha256=r['sha256'],
                unsealed_later_updates_in_log=tail,without_later_sealed_checkpoint=True)
