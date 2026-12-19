"""Frozen W full training, no entry without a future separately signed native scope."""
from pathlib import Path
import argparse, fcntl, importlib, json, math, os, sys, time
from geometry import HW, exact, install_encoder, update_config, verify_layout, verify_batch, preload, decoded, sha
from rolling import ENDS,publish,seal

BASE=Path(__file__).resolve().parent
RUN=Path.home()/'projects/mmd'
PLAN=json.loads((BASE/'contract.json').read_text())
DENSE=RUN/'runs/research/astra-dense1400-20261217a'
SRC=RUN/'runs/research/ecdet_x_migration_20261209/source-guarded-04/ecdetseg'
CFG=SRC.parents[1]/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
OLD=RUN/'runs/research/ecdet-highres-fullimage-prep-20261217a/pair-v2-border-r1'
HIST=RUN/'runs/research/ecdet-highres-fullimage-recovery-20261217a/result'
GQ=RUN/'runs/ops/training-queue/state.json'
GL=RUN/'runs/ops/mmd-next-stage-20261209.gpu.lock'
SEED=46

def guarded(permit,out,stage):
    # No publisher for this future permit exists in preparation scope.
    if not permit or not permit.is_file():raise PermissionError('await separate owner GPU approval and exact native enrollment')
    os.chdir(RUN)
    p=json.loads(permit.read_text()); token=os.getenv('MMD_QUEUE_RUN_TOKEN')
    assert p['scope']==PLAN['scope'] and p['mode']==stage and p['out']==str(out)
    assert p['owner_gpu_authorized'] is True and p['owner_approval'].startswith('Sentinel_')
    assert p['gpu_s']==3900 and p['prep_only'] is False and p['contract_sha256']==sha(BASE/'contract.json')
    assert p['batch']==1 and p['gpu_vendor']=='TX_RTX5050_ONLY'
    assert p['source_files']=={n:sha(BASE/n) for n in ('fit.py','geometry.py','rolling.py','export.py')}
    fd=int(os.environ['MMD_GPU_LOCK_FD']);assert token and os.path.samestat(os.fstat(fd),GL.stat())
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=json.loads(GQ.read_text());scope=q['release_fence']
    assert scope['id']==p['task_id'] and scope['token']==token and scope['gpu']
    job=next(x for x in q['tasks'] if x['spec']['id']==p['task_id'])
    assert job['status']=='running' and job['run_token']==token and job['spec']['authorization']==p['owner_approval']
    assert p['parent_budget_s']>=0  # separately sealed cumulative recovery debit, never inferred from an epoch count
    old=float(p['parent_budget_s']);start=float(job['started'])
    assert math.isfinite(old) and math.isfinite(start) and 0<=old<3900
    cursor=next(k[3:] for k in Path('/proc/self/cgroup').read_text().splitlines() if k.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/cursor.lstrip('/')
    assert int((cg/'memory.max').read_text())<=PLAN['max_host_gib']*(1<<30)
    assert int((cg/'memory.swap.max').read_text())==0
    hs=exact(RUN/'runs/ops/recovery-memory-v1-20261218a/admission.py',
             '8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042')
    spec=importlib.util.spec_from_file_location('wide_existing_runtime_protection',hs)
    hm=importlib.util.module_from_spec(spec);spec.loader.exec_module(hm)
    host=hm.RuntimeGuard(lambda r:print(json.dumps(r),flush=True))
    mon=time.monotonic()+3900.-old-max(0.,time.time()-start)
    before=-1.
    def remain(reserve=10):
        nonlocal before
        t=time.monotonic()
        z=min(float(p['wall_deadline_utc_s'])-time.time(),3900.-old-max(0.,time.time()-start),mon-t)
        if z<=reserve:raise TimeoutError('whole approved native GPU lease exhausted')
        if t-before>=5:
            host.check()
            assert (cg/'memory.swap.current').read_text().strip()=='0'
            files={}
            for k in out.rglob('*'):
                if k.is_file():
                    s=k.stat();files[(s.st_dev,s.st_ino)]=s.st_size
            if sum(files.values())>=PLAN['proposed_new_disk_bytes']-(16<<20):
                raise OSError('split budget storage cap')
            before=t
        return z
    remain(30)
    return remain

def legacy():
    exact(OLD/'paired.py','e5ef64b2a15cdc75f16f85c3736263859a675d2b216373a7a0be032a655299eb')
    exact(OLD/'contract.py','fb3b9607dfc874512d0c6cd396492838ae10bffc17513b876cbabb6a8501855e')
    exact(OLD/'border_resize.py','081cb0ed3c9c3f182cbfc102630e8a2422960e37cd53dad744e582400abf19f9')
    sys.path[:0]=[str(OLD),str(DENSE),str(SRC)]
    return importlib.import_module('paired'),importlib.import_module('contract')

def config(original,out):
    from engine.core import YAMLConfig
    from engine.edgecrafter.hybrid_encoder import HybridEncoder
    install_encoder(HybridEncoder,SRC/'engine/edgecrafter/hybrid_encoder.py')
    c=YAMLConfig(str(CFG),device='cuda',output_dir=str(out),resume=None,tuning=None)
    c.yaml_cfg=update_config(c.yaml_cfg,original.config_pair)
    c.reset_cfg()
    return c

def load_ids():
    p=exact(HIST/'1280-updates.jsonl',PLAN['old_1280_updates_sha256'])
    raw=[json.loads(s) for s in p.read_text().splitlines()]
    assert len(raw)==PLAN['steps'] and all(q[0]==i for i,q in enumerate(raw,1))
    return [int(x[1]) for x in raw]

def fit(permit,out):
    assert out.is_absolute() and out.parent.is_relative_to(RUN/'runs/research')
    remaining=guarded(permit,out,'fit')
    old,origin=legacy()
    from admission_core import capture_rng_state,restore_rng_state,UPSTREAM_COMMIT
    from train_admission import verify_raw_loss_guard,seed_all
    from border_resize import install
    from formal_loop import TrainingGuard
    import torch
    assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.is_bf16_supported()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.memory_reserved()==0
    cap=int(PLAN['max_reserved_gib']*(1<<30))
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    original_parent,a=origin.final_from_receipt(DENSE/'train')
    assert original_parent==DENSE/'train/final.pth' and a['final_checkpoint_sha256']==PLAN['parent_sha256']
    ident=a['identity']
    assert ident['source_commit']==UPSTREAM_COMMIT and ident['config_sha256']==sha(CFG)
    assert ident['train_annotation_sha256']==PLAN['train_annotation_sha256']
    raw=verify_raw_loss_guard(SRC,SRC.parent/'prepare_source_receipt.json')
    assert raw['criterion_sha256']==ident['raw_loss_guard_criterion_sha256']
    ref=HIST/'1280-clock/metadata.json';refj=json.loads(ref.read_text())
    assert refj['model_sha256']==PLAN['old_1280_clock_ema_sha256'] and refj['updates']==PLAN['steps']
    ids=load_ids()
    out.mkdir(mode=0o700,exist_ok=True)
    b=out/'checkpoints';b.mkdir(mode=0o700,exist_ok=True)
    if (out/'fit-terminal.json').exists():raise FileExistsError('completed wide endpoint is immutable')
    seed_all(SEED,torch)
    c=config(origin,out); m=c.model;verify_layout(m)
    config_sha=__import__('hashlib').sha256(json.dumps(c.yaml_cfg,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()
    dl=c.train_dataloader
    install(dl.dataset)
    assert len(dl.dataset)==1400
    # The actual loader json is the original official Train1400, not H600.
    exact(Path(c.yaml_cfg['train_dataloader']['dataset']['ann_file']),PLAN['train_annotation_sha256'])
    ptr=b/'latest.json';n=0
    if ptr.is_file():
        j=json.loads(ptr.read_text())
        cp=exact(b/j['path'],j['sha256'])
        payload=torch.load(cp,map_location='cpu',mmap=True,weights_only=True)
        assert payload['config_sha256']==config_sha and payload['contract_sha256']==sha(BASE/'contract.json')
        n=payload['next_update'];assert n in ENDS and payload['ema']['updates']==n
        if n==PLAN['steps']:
            publish(out/'fit-terminal.json',dict(outcome='COMPLETE_FROZEN_WIDE_FIT',checkpoint=j,
                recipe_sha256=sha(BASE/'contract.json'),config_sha256=config_sha,repaired_from_readable_final=True,
                train_h600_labels_read=False,matched_1280_exposure_identity=True,fit_mode_ema=n,exit_code=0))
            return
        assert n%1400==0
        m.load_state_dict(payload['model'],strict=True)
    else:
        # Fresh adaptation is from the original Dense final EMA, never 1280-clock.
        parent=old.fetch_parent(torch,original_parent,ident)
        m.load_state_dict(preload(parent,m.state_dict()),strict=True)
        del parent
    m.cuda(); old.lock_bn(m)
    criterion=c.criterion.cuda().train();opt=c.optimizer;ema=c.ema.to('cuda')
    rates=old.optimizer_groups(m,opt);assert rates==PLAN['lr_group_max']
    names={id(v):k for k,v in m.named_parameters()}
    groups=[[names[id(x)] for x in g['params']] for g in opt.param_groups]
    assert [len(g) for g in groups]==[56,109,131,229,6,5]
    if n:
        opt.load_state_dict(payload['adamw']);ema.load_state_dict(payload['ema'])
        restore_rng_state(payload['rng'],torch);del payload
        assert ema.updates==n
    else:
        im,t=dl.dataset.load_item(0)
        x,lab=c.val_dataloader.dataset._transforms(im,t)
        assert tuple(x.shape)==(3,*HW) and lab['orig_size'].tolist()==list(im.size)
        with torch.inference_mode():decoded(torch,m.eval(),c.postprocessor.cuda(),x[None],im.size,'cuda')
        old.lock_bn(m);seed_all(SEED,torch)
    # Guard mirrors the mature precision/loss assertions. Frozen axes do not change loss.
    guard=TrainingGuard(torch,m,criterion,opt,max_norm=.1,expect_pred_dtype=torch.bfloat16,
                        expect_loss_dtype=torch.float32,first_steps=1,audit_every=1000).install()
    first=n;ds=[]
    def step(x,targets,s):
        verify_batch(x,targets);image_id=int(targets[0]['image_id'].item())
        assert image_id==ids[s],('historical exposure mismatch',s+1,image_id)
        if not len(targets[0]['labels']):raise RuntimeError(f'empty GT after unchanged sanitization at {s+1}')
        for g,v in zip(opt.param_groups,rates,strict=True):g['lr']=v*min(1.,(s+1)/200)
        opt.zero_grad(set_to_none=True)
        x=x.to('cuda');tt=[{k:v.to('cuda') for k,v in t.items()} for t in targets]
        with torch.autocast('cuda',dtype=torch.bfloat16):y=m(x,targets=tt)
        with torch.autocast('cuda',enabled=False):
            losses=criterion(y,tt,epoch=s//1400,step=s%1400,global_step=s,epoch_step=1400)
            loss=sum(losses.values())
        assert torch.isfinite(loss)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),.1,error_if_nonfinite=True)
        assert g>0
        if s==0:
            p=next(p for k,p in m.named_parameters() if 'dec_score_head' in k and p.grad is not None and p.grad.count_nonzero())
            before=p.detach().clone()
        opt.step()
        if s==0:assert not torch.equal(before,p.detach())
        ema.update(m);assert ema.updates==s+1
        return image_id,float(loss.detach()),float(g)
    log=out/f'updates-from-{first:05d}.jsonl'
    with log.open('x',buffering=1) as f:
        while n<PLAN['steps']:
            loader=iter(old.batches(torch,dl,n//1400))
            while n<PLAN['steps']:
                remaining(14);t=time.monotonic();x,targets=next(loader);res=step(x,targets,n)
                torch.cuda.synchronize();dt=time.monotonic()-t
                n+=1;ds.append(dt)
                f.write(json.dumps([n,*res,dt,torch.cuda.max_memory_reserved()])+'\n')
                if torch.cuda.max_memory_reserved()>cap:raise RuntimeError('reserved CUDA cap')
                if n-first==32:
                    upper=sorted(ds)[math.ceil(.9*len(ds))-1]*1.2
                    req=(PLAN['steps']-n)*upper+480+sum(z>n for z in ENDS)*16
                    publish(out/f'prefix32-from-{first:05d}.json',dict(prefix_updates=32,observed_elapsed_s=sum(ds),
                        guarded_p90_s=upper,required_remaining_s=req,remaining_gpu_s=remaining()))
                    if req>remaining():raise TimeoutError('same 7569 steps do not fit original, stop without shortening')
                if n in ENDS:
                    remaining(25)
                    f.flush();os.fsync(f.fileno())
                    seal(torch,b,dict(parent_sha256=PLAN['parent_sha256'],canvas=list(HW),next_update=n,
                        next_epoch=n//1400,images=n,sampler_seed=SEED,model=m.state_dict(),ema=ema.state_dict(),
                        adamw=opt.state_dict(),base_lr=rates,param_groups=groups,rng=capture_rng_state(torch),
                        contract_sha256=sha(BASE/'contract.json'),config_sha256=config_sha),reader_timeout=min(90,remaining(20)-10))
                    break
            del loader
    guard.remove()
    assert n==ema.updates==PLAN['steps'] and guard.counts['optimizer_calls']==n-first
    final=json.loads(ptr.read_text());assert final['next_update']==PLAN['steps']
    publish(out/'fit-terminal.json',dict(outcome='COMPLETE_FROZEN_WIDE_FIT',checkpoint=final,
        recipe_sha256=sha(BASE/'contract.json'),config_sha256=config_sha,train_h600_labels_read=False,
        matched_1280_exposure_identity=True,fit_mode_ema=PLAN['steps'],exit_code=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--permit',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.permit,a.out)
