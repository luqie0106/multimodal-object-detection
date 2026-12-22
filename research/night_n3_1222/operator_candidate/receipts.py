"""Verify exact native R5 and its later official CPU receipts without touching GPU/state."""
from pathlib import Path
from admission import checked_read,digest,pin
from decision import parse


def stable(path,accept_sha=None):
    p=Path(path)
    if not p.is_absolute() or p.resolve()!=p:
        raise ValueError('receipt path not canonical')
    b=checked_read(p); h=digest(b)
    if accept_sha and h!=accept_sha:
        raise ValueError('receipt digest mismatch')
    o=parse(b)
    if not isinstance(o,dict):
        raise ValueError('receipt must be an object')
    return h,o


def gpu_complete(q, task_id, expected_spec, terminal_expected=None):
    r=[z for z in q['tasks'] if z['spec']['id']==task_id]
    if len(r)!=1 or r[0]['spec']!=expected_spec:
        raise ValueError('wrong native identity/spec')
    row=r[0]
    p=row.get('release_proof') or {}; k=p.get('kernel_gpu_lock') or {}; m=row.get('formal_terminal') or {}
    if (row.get('status')!='done' or row.get('task_outcome')!='COMPLETED' or row.get('exit_code')!=0
        or row.get('stage')!=len(expected_spec['stages']) or row.get('pid')
        or p.get('safe') is not True or k.get('safe') is not True
        or k.get('kernel_reacquired_after_prior_handle_closed') is not True
        or m.get('kind')!='fresh' or expected_spec['terminal_receipt']!=m.get('path')):
        raise ValueError('native task not freshly, physically complete')
    if terminal_expected and terminal_expected!=m['sha256']:
        raise ValueError('native terminal expected SHA differs')
    return stable(m['path'],m['sha256'])


def official_n1_n2_arm(q, arm, family, expected_spec, receipt_path, receipt_sha, native_terminal_sha):
    h,gpu=gpu_complete(q,expected_spec['id'],expected_spec,native_terminal_sha)
    sha,s=stable(receipt_path,receipt_sha)
    if (s.get('outcome')!='COMPLETE_NIGHT_H600_E05_EXACT_ARM' or s.get('arm')!=arm or s.get('family')!=family
        or s.get('queue_terminal_sha256')!=h or s.get('export_sha256')!=(gpu.get('native_export_sha256') or gpu.get('export_sha256'))
        or s.get('gpu') is not False or s.get('official_12class') is not True or s.get('h600_images')!=600
        or s.get('h600_gt')!=4028 or s.get('added_stream_weight')!=2
        or not {'P13E2','P2E2','native_single'}<=set(s.get('results') or {})):
        raise ValueError('not an exact official arm result')
    out=Path(receipt_path).parent
    before,bl=stable(out/'before-labels.json',s['seal'])
    if (s.get('seal')!=before or bl.get('inputs_blind') is not True
        or bl.get('queue_terminal_sha256')!=h or bl.get('pin')!=s['export_sha256']):
        raise ValueError('before-labels seal mismatch')
    for n in ('P13E2-scores.npz','P2E2-scores.npz'):
        if digest(checked_read(out/n))!=s.get('score_assets',{}).get(n):
            raise ValueError('official array no longer matches its receipt')
    return sha,s


def scratch_complete(q, spec, published_canonical, phase):
    h,obj=gpu_complete(q,spec['id'],spec)
    d=Path(spec['directory']).parent
    cap=obj.get('max_reserved_bytes')
    if (obj.get('mode')!='smoke' or obj.get('outcome')!='COMPLETE' or obj.get('effective_updates')!=32
        or obj.get('fresh_process_restored_step1') is not True or obj.get('native_task_id')!=spec['id']
        or obj.get('phase')!=phase or d.name!=obj.get('attempt_dir')
        or type(cap) is not int or not 0<cap<=int(7.6*1024**3)):
        raise ValueError('scratch did not verify the subscribed course')
    stable(published_canonical,h)
    return h,obj
