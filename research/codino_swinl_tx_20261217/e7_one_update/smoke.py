"""One authorized E6->E7 absolute update, observational memory only. No archive writes."""
import argparse
import json
import fcntl
import math
import os
import random
import resource
from pathlib import Path
import stat
import subprocess
import sys
from time import monotonic

D=Path(__file__).resolve().parent
R=Path.home()/'projects/mmd'
OLD=R/'runs/research/astra-codino-swinl-train1400-20261218a'
KEEP=R/'runs/research/astra-codino-swinl-source-preserved-20261218a'
SOURCE=KEEP/'checkpoint-inode-10498050.ckpt'
S='7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09'
OLD_PLAN='beb6043f8d6a461ce2b3aac299feb30aa6dd99eb8e167cc82da43c30ea6d566e'
GPU=R/'runs/ops/mmd-next-stage-20261209.gpu.lock'
READY=KEEP/'e6-verification.json'
SCOPE='codino_swinl_e6_one_update_resume_smoke_only'
import memory_evidence as counts

def read(p): return json.loads(p.read_text())
def write(p,d):
    with p.open('x') as f: json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def stamp(x): return (x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
def receipt():
    prior=read(READY); st=SOURCE.stat(follow_symlinks=False)
    assert prior['checkpoint_status']=='PASS_ACTUAL_E6_CPU_MMAP'
    assert prior['sha256']==S and prior['size']==475921413==st.st_size and prior['inode']==10498050==st.st_ino
    assert str(SOURCE)==prior['snapshot'] and stat.S_ISREG(st.st_mode) and st.st_nlink>=2
    assert prior['optimizer_step_range']==[4200,4200] and prior['stored_lr']==1e-6
    return prior,st
def driver():
    def call(*a):
        return subprocess.check_output(['nvidia-smi',*a,'--format=csv,noheader,nounits'],text=True,timeout=3).strip().splitlines()
    found=call('--query-gpu=index,uuid,memory.total,memory.used,memory.free')
    assert len(found)==1
    idx,uid,total,used,free=(x.strip() for x in found[0].split(','))
    assert idx=='0' and uid.startswith('GPU-')
    lines=call('--query-compute-apps=gpu_uuid,pid,used_gpu_memory')
    a=[]
    for row in lines:
        if 'No running processes' in row or not row.strip():continue
        dev,pid,mb=(x.strip() for x in row.split(','))
        assert dev==uid and pid.isdecimal()
        a.append(dict(pid=int(pid),MiB=int(mb) if mb.isdecimal() else None))
    return dict(uuid=uid,total_MiB=int(total),used_MiB=int(used),free_MiB=int(free),compute_apps=a,
                own_process_driver_MiB=next((x['MiB'] for x in a if x['pid']==os.getpid()),None),
                scope='one sampled driver instant; includes non-Torch context/workspace; not a peak')
def authorize(a):
    import hashlib
    r=read(a.release)
    assert r['scope']==SCOPE and r['target']==[7,4201] and r['source_sha256']==S
    assert r['owner_authorization']=='Sentinel_33b55e3e5b008191935ad6982ab42f19'
    assert r['telemetry_authorization']=='Sentinel_f6cdd4aed2d88191a586e49058ee21ab'
    assert 30<r['gpu_s']<=300 and r['resume_lr']=='read_unchanged_from_saved_adamw_group'
    assert r['smoke_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert r['memory_evidence_sha256']==hashlib.sha256((D/'memory_evidence.py').read_bytes()).hexdigest()
    assert a.deadline>monotonic()+15
    first=(r['B_terminal_sha256'],r['B_terminal_path'])
    assert hashlib.sha256(Path(first[1]).read_bytes()).hexdigest()==first[0]
    sys.path.insert(0,str(OLD/'code'))
    import formal as F
    sys.path.insert(0,str(R/F.CACHE))
    from isolate_a import lease
    lease()
    assert F.digest(F.PLAN)==OLD_PLAN
    for k,h in r['source_code_sha256'].items():assert F.digest(OLD/'code'/k)==h
    assert F.digest(OLD/'asset-preflight.txt')==r['old_preflight_sha256']
    return F
def run(a):
    F=authorize(a)
    prior,st=receipt()
    import torch
    for helper, h in {'epoch_resume_prep.py':'c0a01aabffbee432aa8a296ac350aca93c2f5807a0b0b92ff85344720598d457',
                      'verify_e6_source.py':'411a4b3671f5c200ff45b53e6c89fba37cb8ab2e1563473fbcd09f760c297edd'}.items():
        assert F.digest(KEEP/'code'/helper)==h
    sys.path.insert(0,str(KEEP/'code'))
    import epoch_resume_prep as E
    from verify_e6_source import pinned_read
    from admission import RuntimeGuard
    a.out.mkdir(mode=0o700,exist_ok=False)
    gpu_pre=driver()
    ctx=RuntimeGuard(lambda d:F.progress(a.out,d))
    ctx.check()
    t0=monotonic()
    try:
        doc,sha,disk=pinned_read(SOURCE)
        assert sha==S and stamp(disk)==stamp(st)
        b=E.validate(doc,F.config(),OLD_PLAN)
        assert b['epoch_completed']==6 and b['update_completed']==4200 and b['next_lr'] is None and not b['numpy_rng']
        p=F.config()
        m,fit,freeze,torch=F.setup(a,p,a.deadline)
        from feed import loader
        from fused_msda import COUNTS
        from ops_bridge import CALLS
        E.merge_nonbackbone(doc,m,torch,prior['official_swin_sha256'])
        m.cuda().train()
        m.data_preprocessor._non_blocking=True
        fr=freeze.signature(m)
        params=freeze.opt_groups(m); saved,=doc['optimizer']['param_groups']
        assert len(params)==len(doc['optimizer']['state'])==356
        for j,v in zip(saved['params'],params):
            old=doc['optimizer']['state'][j]
            assert v.shape==old['exp_avg'].shape==old['exp_avg_sq'].shape and float(old['step'])==4200
        opt=torch.optim.AdamW(params,lr=saved['lr'],betas=saved['betas'],eps=saved['eps'],
                              weight_decay=saved['weight_decay'],fused=True)
        opt.load_state_dict(doc['optimizer'])
        assert opt.param_groups[0]['lr']==prior['stored_lr']==1e-6
        opt.zero_grad(set_to_none=True)
        safe_fp32=fit.safe_loss(m,torch,'cuda')
        seq=fit.annotation()
        assert len(seq)==p['images']==1400 and p['accumulate']==2
        seq=F.order(seq,p['seed'],7)
        random.setstate(doc['python_rng'])
        torch.set_rng_state(doc['torch_rng'])
        torch.cuda.set_rng_state(doc['cuda_rng'],0)
        del doc
        # Smoke-only keeps the saved LR. Original formal schedule must reject 4,201.
        # No new LR curve is evaluated here; no exact NumPy byte state is fabricated.
        allocator_startup_restore=counts.snapshot(torch.cuda)
        torch.cuda.reset_peak_memory_stats()
        telemetry=[]
        it=iter(loader(seq))
        t1=monotonic()
        values=[]
        for k in (0,1):
            F.require_time(a.deadline,12)
            raw=next(it)
            assert int(raw[3]['img_id'])==int(seq[k][0]['id'])
            pack=fit.native_pack(m,raw,pin=True);del raw
            assert tuple(pack['inputs'].shape)==(1,3,768,1365)
            loss,parts=fit.loss_parts(m,pack,torch,'cuda')
            (loss/2).backward()
            values.append(loss.detach())
            del loss,parts,pack
            telemetry.append(counts.snapshot(torch.cuda))
            ctx.check()
        del it
        assert COUNTS['fused_forward']==CALLS['msda']>0 and COUNTS['fused_backward']>0 and not COUNTS['cpu_reference']
        paths=freeze.group_grad(m)
        grad=torch.nn.utils.clip_grad_norm_(params,p['clip_grad'],error_if_nonfinite=True)
        active=[q for q in params if q.grad is not None]
        assert active
        witness=next(q for q in active if 0<q.numel()<=4096)
        before=witness.detach().clone()
        driver_pre_step=driver()
        opt.step() # single update, no loop and no save of model/optimizer
        torch.cuda.synchronize()
        gauged=[int(v) for v in torch.stack([opt.state[q]['step'] for q in active]).cpu()]
        assert all(x==4201 for x in gauged) and not torch.equal(before,witness)
        g,l=float(grad),float(torch.stack(values).mean())
        assert math.isfinite(l) and math.isfinite(g) and g>0
        telemetry.append(counts.snapshot(torch.cuda))
        driver_post_step=driver()
        freeze.check_immutable(m,fr)
        assert stamp(SOURCE.stat(follow_symlinks=False))==stamp(st)
        gf=getattr(torch.cuda,'get_per_process_memory_fraction',None) or getattr(torch.cuda.memory,'get_per_process_memory_fraction',None)
        mem_cfg={k:os.environ.get(k) for k in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','CUDA_VISIBLE_DEVICES','TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT')}
        u=resource.getrusage(resource.RUSAGE_SELF)
        write(a.out/'exactly-one-update.json',dict(
            status='PASS_GPU_E7_UPDATE4201_SMOKE_NOT_CONTINUATION',epoch=7,update=4201,steps=1,microbatches=2,
            previous_epoch=6,previous_update=4200,checkpoint_sha256=S,lr=opt.param_groups[0]['lr'],
            rng_restored=['python','torch CPU','torch CUDA0'],numpy_rng='historically not saved/not fabricated',
            loss=l,grad_norm=g,trainable_with_grad=len(active),optimizer_exact_4201=len(gauged),
            startup_restore_allocator=allocator_startup_restore,
            param_witness_changed=True,fp32_paths=safe_fp32,gradient_paths=paths,allocator_samples=telemetry,
            allocator_peak_rules='7.35 GiB warning only; real Torch/driver fatal retained',
            allocator_backend=torch.cuda.memory.get_allocator_backend(),
            observed_process_allocator_fraction=gf(0) if callable(gf) else None,
            allocator_environment=mem_cfg,driver_before_cuda_setup=gpu_pre,driver_before_step=driver_pre_step,
            driver_after_step=driver_post_step,dispatch=dict(COUNTS),cpu_s=u.ru_utime+u.ru_stime,
            duration_s=monotonic()-t0,update_s=monotonic()-t1,source_inode_unchanged=True,
            archive_weights_written=False,long_training_authorized=False,h600=False,test1000=False))
    except Exception as e:
        write(a.out/'failure.json',dict(outcome=counts.classification(e,torch.cuda.OutOfMemoryError),
                   error=repr(e),full_continuation=False,source_untouched=True,h600=False))
        raise

if __name__=='__main__':
    aa=argparse.ArgumentParser()
    aa.add_argument('release',type=Path);aa.add_argument('out',type=Path);aa.add_argument('deadline',type=float)
    a=aa.parse_args();a.root=R
    sys.path.insert(0,str(R/'runs/ops/recovery-memory-v1-20261218a'))
    run(a)
