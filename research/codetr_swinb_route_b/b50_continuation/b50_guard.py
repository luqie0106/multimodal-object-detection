"""Fail-closed access to the real #147 immutable checkpoint, no GPU required."""
from dataclasses import dataclass
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import random
import re
import struct
import sys

ROOT=Path.home()/'projects/mmd'
B=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a'
INITIAL=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a'
GPU_LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
OLD_CARD='Sentinel_904082f1b8948191b8000f3eeac7df89'
B_INPUTS='620a9dcce547568da2b9ba3e8214278ba0497d7bfda77f68fefeb3387d182224'
B_PREFLIGHT='105a2caad3a30398591f963c2580ee34da8fa24eb35d445cd48aa6313857b08f'
B_QUEUE='54af8ebbfbad85b1d3ffd168039ffc5647f75e327be12357a98cff8d9123289a'
B_KERNEL='ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7'
STEPS_PER_EPOCH=700
END_STEP=35000


def sha(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def check(path,expected):
    if not re.fullmatch(r'[a-f0-9]{64}',expected) or path.is_symlink() or sha(path)!=expected:
        raise ValueError('immutable digest mismatch: '+str(path))
    return path


def read(p):
    return json.loads(Path(p).read_bytes())


def clock(epoch):
    return dict(epoch=epoch+1,global_updates=STEPS_PER_EPOCH*epoch,next_microbatch=0,
                accumulation=2,microbatches_per_epoch=1400,max_updates=END_STEP)


def legacy_clock():
    return {**clock(10),'max_updates':7000}


def rows_for_epoch(rows,epoch):
    """Original #147 order, epoch here is one-based."""
    if len(rows)!=1400 or not 1<=epoch<=51:
        raise ValueError('fixed official full-data clock required')
    ix=list(range(len(rows))); rng=random.Random(46+epoch-1); rng.shuffle(ix)
    return [rows[i] for i in ix],[bool(rng.randrange(2)) for _ in ix]


def order_digest(rows,epoch):
    rr,f=rows_for_epoch(rows,epoch)
    return sha256(json.dumps([(x['id'],y) for x,y in zip(rr,f)],separators=(',',':')).encode()).hexdigest()


def fixed_release_hashes():
    check(B/'inputs.json',B_INPUTS);check(B/'preflight.json',B_PREFLIGHT);check(B/'queue.release.json',B_QUEUE)
    prep=read(B/'preflight.json')
    if prep['manifest_sha256']!=B_INPUTS or prep['approval']!=OLD_CARD:
        raise ValueError('wrong scientific path')
    check(B/'fit.permit.json',prep['fit_permit_sha256'])
    fit=read(B/'fit.permit.json')
    if (fit['updates'],fit['epochs'],fit['profile'],fit['mode'])!=(7000,10,'last_stage','fit'):
        raise ValueError('not previously qualified B10')
    files={x['path']:x['sha256'] for x in read(B/'inputs.json')['files']}
    for n in ('formal_transfer.py','route_b.py','ops.py','transfer_profiles.py','resume_state.py'):
        path=B/'code'/n; check(path,files[str(path.relative_to(ROOT))])
    return fit,prep,files


@dataclass(frozen=True)
class Terminal:
    endpoint:Path
    resume:Path
    fit_release:Path
    finish:Path
    result_meta:dict
    launch_permit:dict


def terminal():
    launch,prep,files=fixed_release_hashes()
    run=B/'fit'; rd=B/'fit-release.json'
    if not rd.is_file():
        return None,'NO_TERMINAL_FIT_RECEIPT'
    rr=read(rd)
    if rr['outcome']!='PHASE_PASS' or rr.get('authorization')!=OLD_CARD or rr.get('mode')!='fit':
        return None,'FIT_ENGINEERING_STOP_OR_WRONG_IDENTITY'
    a=read(run/'finished.json')
    if (a['profile'],a['scope'],a['updates'])!=('last_stage','fit',7000):
        raise ValueError('did not finish exact 7000')
    endpoint=check(run/'final-native.pth',a['final_sha256'])
    if rr['endpoint_sha256']!=a['final_sha256']:
        raise ValueError('outer fit and native endpoint differ')
    meta=read(run/'resume-release.json')
    if rr.get('resume')!=meta:
        raise ValueError('outer and inner resume receipts differ')
    if meta['outcome']!='RESUME_STATE_SEALED':
        return None,'NATIVE_ENDPOINT_ONLY_'+meta['outcome']
    if (meta['epoch'],meta['updates'],meta['native_sha256'])!=(10,7000,a['final_sha256']):
        raise ValueError('resume not the same epoch-10 optimizer endpoint')
    p=check(run/'final-resume.pth',meta['sha256'])
    if p.stat().st_size!=meta['bytes']:
        raise ValueError('resume file size differs')
    return Terminal(endpoint,p,rd,run/'finished.json',meta,launch),'SEALED_BYTES_VERIFIED_NOT_YET_RESTORED'


def use_original():
    # Explicit host-bound sources; no fallback to the present project or cwd.
    fixed_release_hashes()
    sys.path.insert(0,str(B/'code'))
    import formal_transfer as ft
    import route_b as rb
    import transfer_profiles as tp
    import resume_state as rs
    if any(Path(m.__file__).resolve().parent!=B/'code' for m in (ft,rb,tp,rs)):
        raise ValueError('imports not from the immutable deployed B10 entry')
    return ft,rb,tp,rs


def legacy_state_contract(meta,state,rows):
    ft,rb,tp,rs=use_original()
    expect=dict(official_parent_sha=meta.launch_permit['parent_sha256'], training_labels_sha=meta.launch_permit['fit_annotation_sha256'],
        spec_sha=sha(B/'fit.permit.json'),source_sha=sha(B/'code'/'formal_transfer.py'),kernel_sha=B_KERNEL)
    ids=state['identity'];rs.checked_identity(ids)
    if ids!=expect or state['clock']!=legacy_clock() or state['schema']!='b10-compact-resume-v1':
        raise ValueError('wrong original parameter, schedule or sample boundary')
    if state['paired_native_sha256']!=meta.result_meta['native_sha256'] or state['completed_epoch']!=10:
        raise ValueError('checkpoint from another endpoint')
    sm=state['sampler'];sc=state['scheduler']
    if sm!={'seed':46,'epoch_order_sha':order_digest(rows,11),'transform_sha':expect['source_sha']}:
        raise ValueError('regenerated epoch-11 order/hash mismatch')
    if sc['policy_sha']!=sha(B/'code'/'transfer_profiles.py') or sc['next_global_update']!=7000:
        raise ValueError('old final LR/cursor not exactly as sealed')
    return expect


def check_rng_layout(rng):
    import torch
    if set(rng)!={'cpu','cuda','python','numpy'} or len(rng['cuda'])!=1:
        raise ValueError('not a full original single-device RNG state')
    if torch.__version__.partition('+')[0]!='2.7.1':
        raise ValueError('CUDA RNG layout not admitted for this Torch version')
    cpu,cuda=rng['cpu'],rng['cuda'][0]
    tmpl=torch.Generator(device='cpu').get_state()
    def bytes_layout(x,shape):
        return (torch.is_tensor(x) and x.device.type=='cpu' and
                x.dtype==torch.uint8 and x.shape==shape and x.is_contiguous())
    if not bytes_layout(cpu,tmpl.shape):
        raise ValueError('CPU RNG native byte layout differs')
    # PyTorch v2.7.1 CUDAGeneratorImpl: uint64 seed, int64 Philox offset.
    # Check the actual byte serialization; never instantiate a CUDA generator on this route.
    if not bytes_layout(cuda,torch.Size([16])):
        raise ValueError('CUDA RNG native 16-byte Philox layout differs')
    _seed,offset=struct.unpack('=Qq',cuda.numpy().tobytes())
    if offset%4:
        raise ValueError('CUDA Philox offset is not a multiple of four')
    return dict(cpu_rng_bytes=cpu.numel(),cuda_rng_bytes=cuda.numel(),cuda_philox_offset_mod4=offset%4)


def numeric_state_checks(state,opt,expected_last_multiplier):
    import torch
    rng_summary=check_rng_layout(state['rng'])
    if not isinstance(state['rng']['python'],tuple) or len(state['rng']['python'])!=3:
        raise ValueError('invalid Python RNG structure')
    if len(state['rng']['numpy'])!=5 or state['rng']['numpy'][0]!='MT19937' or len(state['rng']['numpy'][1])!=624:
        raise ValueError('NumPy RNG state absent/invalid')
    groups=state['optimizer']['param_groups']
    recorded_lrs=state['scheduler']['last_group_lrs']
    bases=[float(g['initial_lr']) for g in opt.param_groups]
    if not bases or len(groups)!=len(bases) or recorded_lrs!=[g['lr'] for g in groups]:
        raise ValueError('AdamW group or terminal LR bookkeeping incomplete')
    for g,lr,base in zip(groups,recorded_lrs,bases):
        if float(lr)!=base*expected_last_multiplier or float(g['initial_lr'])!=base:
            raise ValueError('AdamW terminal LR is not the fixed continuity point')
    st=state['optimizer']['state']
    actual=0; lo=state['clock']['global_updates']; hi=0
    for g,real in zip(groups,opt.param_groups):
        if len(g['params'])!=len(real['params']):raise ValueError('parameter mapping changed')
        for n,p in zip(g['params'],real['params']):
            if n not in st:continue # valid untouched/lazy paths are disclosed, not faked
            values=st[n]
            if set(values)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('wrong AdamW state')
            step=int(values['step'].item())
            if not 1<=step<=state['clock']['global_updates'] or step!=values['step'].item():
                raise ValueError('invalid AdamW moment age')
            for k in ('exp_avg','exp_avg_sq'):
                x=values[k]
                if x.shape!=p.shape or x.dtype!=torch.float32 or not torch.isfinite(x).all():
                    raise ValueError('AdamW moments not actual finite FP32 of correct shape')
            lo=min(lo,step);hi=max(hi,step);actual+=1
    if not 0<actual<=sum(len(g['params']) for g in groups):
        raise ValueError('no optimizer can be resumed without real acquired moments')
    return dict(active_adam_states=actual,adam_state_step_min=lo,adam_state_step_max=hi,
                **rng_summary)


def tensor_bytes_equal(a,b):
    import torch
    return (torch.is_tensor(a) and torch.is_tensor(b) and a.device.type==b.device.type=='cpu'
            and a.shape==b.shape and a.dtype==b.dtype
            and ((a.data_ptr()==b.data_ptr() and a.stride()==b.stride()) or torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8),
                b.contiguous().reshape(-1).view(torch.uint8))))


def verify_loaded_optimizer(opt,expected):
    # Compare the loaded real optimiser, not just the serialized tensors.
    loaded=opt.state_dict()
    e=expected['param_groups']; actual=loaded['param_groups']
    if len(e)!=len(actual):
        raise ValueError('loaded AdamW group count differs')
    e_to_actual={}
    for before,after in zip(e,actual):
        if set(before)!=set(after) or any(before[k]!=after[k] for k in before if k!='params'):
            raise ValueError('loaded AdamW group options/LR changed')
        if len(before['params'])!=len(after['params']):
            raise ValueError('loaded AdamW group parameter count differs')
        for k,v in zip(before['params'],after['params']):
            if k in e_to_actual or v in e_to_actual.values():
                raise ValueError('non-bijective loaded AdamW parameter mapping')
            e_to_actual[k]=v
    if not set(expected['state'])<=set(e_to_actual) or set(loaded['state'])!={e_to_actual[k] for k in expected['state']}:
        raise ValueError('loaded AdamW state identities changed')
    for orig,v in expected['state'].items():
        after=loaded['state'][e_to_actual[orig]]
        if set(v)!=set(after) or any(not tensor_bytes_equal(x,after[k]) for k,x in v.items()):
            raise ValueError('loaded AdamW step or moment bytes differ')
    return dict(restored_adam_state_bytes_equal=len(loaded['state']),
                restored_adam_group_count=len(actual),
                restored_group_parameter_counts=[len(g['params']) for g in actual],
                restored_group_lrs=[g['lr'] for g in actual])


def verify_human_cpu(meta,full=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('explicit CUDA-hidden CPU verification only')
    ft,rb,tp,rs=use_original()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    state=torch.load(meta.resume,map_location='cpu',mmap=True,weights_only=True)
    rows=ft.legal_rows(False)
    identity=legacy_state_contract(meta,state,rows)
    opt_count=dict(state_fields=sorted(state),rng_fields=sorted(state['rng']),clock=state['clock'],
                   adamw_state_tensors=len(state['optimizer']['state']),native_bytes=meta.endpoint.stat().st_size,
                   resume_bytes=meta.resume.stat().st_size,native_sha256=meta.result_meta['native_sha256'],
                   resume_sha256=meta.result_meta['sha256'])
    if not full:return {'validation':'REAL_DESERIALIZED_FIELDS_NOT_RESTORED',**opt_count}
    m,_,_=rb.build(INITIAL/'upstream',INITIAL/'input'/'official.pth')
    tp.set_profile(m,'last_stage')
    o,_=tp.optimizer(m,'last_stage',fused=False)
    opt_count.update(numeric_state_checks(state,o,.10))
    rs.restore_values(m,o,state,identity,lambda c,s,p:None) # already checked exact above
    opt_count.update(verify_loaded_optimizer(o,state['optimizer']))
    opt_count.update(sampler_next_epoch_order_sha256=state['sampler']['epoch_order_sha'],
                     scheduler_next_global_update=state['scheduler']['next_global_update'])
    original=torch.load(meta.endpoint,map_location='cpu',mmap=True,weights_only=True)
    reconstructed=m.state_dict()
    if set(original)!=set(reconstructed) or any(not tensor_bytes_equal(v,original[k]) for k,v in reconstructed.items()):
        raise ValueError('actual restored frozen+live model differs bytewise from official inference state')
    # Verify CPU RNG components can form live valid states, but never call CUDA here.
    from copy import deepcopy
    q=deepcopy(state['rng']['python'])
    random.Random().setstate(q)
    rs.np.random.RandomState().set_state((state['rng']['numpy'][0],
        rs.np.asarray(state['rng']['numpy'][1],dtype=rs.np.uint32),*state['rng']['numpy'][2:]))
    torch.Generator(device='cpu').set_state(state['rng']['cpu'])
    if torch.cuda.is_initialized():raise ValueError('unexpected GPU execution')
    return {'validation':'REAL_CPU_RESTORATION_PTH_TENSOR_EQUAL_ADAM_CURSOR_OK',
            'gpu_recovery_validated':False, 'model_tensor_count':len(reconstructed),**opt_count}


if __name__=='__main__':
    if sys.argv[1:] not in (['receipt'],['state-fields'],['restore-cpu']):raise SystemExit('explicit read-only verification mode required')
    p,status=terminal()
    if p is None:print(json.dumps({'status':status,'gpu':False}));sys.exit(0)
    if sys.argv[1]=='receipt':
        print(json.dumps(dict(status=status,native=str(p.endpoint),resume=str(p.resume),**p.result_meta),indent=2))
    else:
        print(json.dumps(verify_human_cpu(p,full=sys.argv[1]=='restore-cpu'),indent=2))
