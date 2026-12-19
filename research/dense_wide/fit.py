"""Frozen W full training, no entry without a future separately signed native scope."""
from pathlib import Path
from uuid import uuid4
import argparse, fcntl, importlib, importlib.util, json, math, os, sys, time
from geometry import HW, exact, install_encoder, update_config, verify_layout, verify_batch, preload, decoded, sha
from rolling import ENDS,attempt_stem,check_room,publish,seal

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
# Fixed from the deployed legacy experiment and upstream geometry contract.
DEPENDENCY_SHA={
 SRC/'engine/edgecrafter/decoder.py':'78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef',
 SRC/'engine/edgecrafter/postprocessor.py':'31e5b0ef23dc97a78c43255f17dabc113dc8d32e20df54f429daad49187a6135',
 SRC/'engine/edgecrafter/utils.py':'aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929',
 SRC/'engine/edgecrafter/box_ops.py':'2a97ccb412b4a668a999e6ab31da8fa653d3e589535385267a3d11c9fc2f6580',
 SRC/'engine/data/dataloader.py':'deaa88442d9338760c745342542ffbee004d4dfaf76480c53deb630fff5e6472',
 SRC/'engine/data/dataset/coco_dataset.py':'2da84de09880ccb1f83dcc7dc1c6c198fdc9aef659560de4174028a819d86a87',
 SRC/'engine/data/transforms/_transforms.py':'7ef72204fb6b399edf6239e7a535d71d21715541ae312b83640c16c5be1fd185',
 SRC/'engine/data/transforms/container.py':'9a083cf5fb54946787b4c7848dfc379e632e4c675d828a09bbc0523e83b359d9',
 SRC/'engine/data/transforms/functional.py':'ff7aedcdf27a1d6c2897790f2b155b1d1c74a827915f37594017bf70959e9cec',
 DENSE/'admission_core.py':'fbf2b8b35f0aa7f88fd21733318bc725f76cb6e9727509984235a8a441c09e7d',
 DENSE/'train_admission.py':'a0fc8c9ec2d92d26012c33eab9cbea631df1113c679eda7033bfeddc03005bd0',
 DENSE/'formal_loop.py':'c3e048cc26ce48f28e717a610ba6921ac86a6ea41aa090b438632e80d579e316',
 DENSE/'ecdet_adapter.py':'3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7',
}

def finite_wall_deadline(p):
    x=p['wall_deadline_utc_s']
    if type(x) not in (float,int) or not math.isfinite(x) or x<=time.time():
        raise ValueError('native permit needs a finite future UTC hard stop')
    return x

def restore_adamw(opt,groups,payload):
    assert groups==payload['param_groups'],'saved optimizer member identity/order differs'
    opt.load_state_dict(payload['adamw'])

def guarded(permit,out,stage):
    # No publisher for this future permit exists in preparation scope.
    if not permit or not permit.is_file():raise PermissionError('await separate owner GPU approval and exact native enrollment')
    os.chdir(RUN)
    p=json.loads(permit.read_text()); token=os.getenv('MMD_QUEUE_RUN_TOKEN')
    fusion=Path.home()/'miniconda3/envs/fusion'
    assert Path(sys.executable)==fusion/'bin/python' and Path(sys.prefix)==fusion and p['fusion_python']==sys.executable
    assert p['scope']==PLAN['scope'] and p['mode']==stage and p['out']==str(out)
    assert p['owner_gpu_authorized'] is True and p['owner_approval'].startswith('Sentinel_')
    assert p['gpu_s']==3900 and p['prep_only'] is False and p['contract_sha256']==sha(BASE/'contract.json')
    assert p['batch']==1 and p['gpu_vendor']=='TX_RTX5050_ONLY'
    assert p['source_files']=={n:sha(BASE/n) for n in ('fit.py','geometry.py','rolling.py','export.py')}
    fd=int(os.environ['MMD_GPU_LOCK_FD']);assert token
    q=json.loads(GQ.read_text());scope=q['release_fence']
    assert scope['id']==p['task_id'] and scope['token']==token and scope['gpu']
    job=next(x for x in q['tasks'] if x['spec']['id']==p['task_id'])
    assert job['status']=='running' and job['run_token']==token and job['spec']['authorization']==p['owner_approval']
    assert job['pid']==scope['pgid']==int(os.environ['W_NATIVE_PARENT_PID'])
    assert os.path.samestat(Path(f"/proc/{scope['pgid']}/fd/{fd}").stat(),GL.stat())
    assert p['parent_budget_s']==11.809052327393147  # exact original W lease debit
    wall=finite_wall_deadline(p)
    old=float(p['parent_budget_s']);start=float(job['started'])
    assert math.isfinite(old) and math.isfinite(start) and 0<=old<3900
    cursor=next(k[3:] for k in Path('/proc/self/cgroup').read_text().splitlines() if k.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/cursor.lstrip('/')
    assert cg.name==os.environ['W_NATIVE_LEAF_UNIT'] and os.getenv('INVOCATION_ID')
    assert int((cg/'memory.max').read_text())<=PLAN['max_host_gib']*(1<<30)
    assert int((cg/'memory.swap.max').read_text())==0
    host=load_runtime_guard()(lambda r:print(json.dumps(r),flush=True))
    mon=float(os.environ['W_NATIVE_HARD_MONO']);assert math.isfinite(mon) and p['deadline_monotonic']==mon
    before=-1.
    def remain(reserve=10):
        nonlocal before
        t=time.monotonic()
        z=min(wall-time.time(),3900.-old-max(0.,time.time()-start),mon-t)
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

def load_runtime_guard(path=None):
    # Both real native leaves call this loader in a fresh Linux interpreter.
    if path is None:path=RUN/'runs/ops/recovery-memory-v1-20261218a/admission.py'
    hs=exact(path,'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042')
    spec=importlib.util.spec_from_file_location('wide_existing_runtime_protection',hs)
    hm=importlib.util.module_from_spec(spec);spec.loader.exec_module(hm)
    return hm.RuntimeGuard


def legacy():
    for p,digest in DEPENDENCY_SHA.items():exact(p,digest)
    exact(OLD/'paired.py','e5ef64b2a15cdc75f16f85c3736263859a675d2b216373a7a0be032a655299eb')
    exact(OLD/'contract.py','fb3b9607dfc874512d0c6cd396492838ae10bffc17513b876cbabb6a8501855e')
    exact(OLD/'border_resize.py','081cb0ed3c9c3f182cbfc102630e8a2422960e37cd53dad744e582400abf19f9')
    sys.path[:0]=[str(OLD),str(DENSE),str(SRC)]
    return importlib.import_module('paired'),importlib.import_module('contract')

def cpu_import_check(stage):
    # Diagnostic argv only: exercises the actual child loader/imports, not
    # admission, any training or GPU permission. No image or weight is loaded.
    if os.getenv('CUDA_VISIBLE_DEVICES')!='' or 'MMD_QUEUE_RUN_TOKEN' in os.environ:
        raise PermissionError('use a separately CUDA-hidden cold CPU process without a native token')
    t=time.monotonic()
    cls=load_runtime_guard()
    runtime=cls(lambda m:None)
    if not callable(runtime.check) or runtime.last is not None:raise RuntimeError('wrong guard import')
    old,origin=legacy()
    import torch
    from engine.core import YAMLConfig
    from engine.edgecrafter.hybrid_encoder import HybridEncoder
    if stage=='fit':
        from admission_core import capture_rng_state,restore_rng_state
        from train_admission import verify_raw_loss_guard,seed_all
        from formal_loop import TrainingGuard
        from border_resize import install
        syms=(YAMLConfig,HybridEncoder,old.batches,origin.final_from_receipt,capture_rng_state,
              restore_rng_state,verify_raw_loss_guard,seed_all,TrainingGuard,install)
    elif stage=='export':
        from ecdet_adapter import native_to_rows,nms_top100
        from engine.edgecrafter.postprocessor import PostProcessor
        syms=(YAMLConfig,HybridEncoder,PostProcessor,native_to_rows,nms_top100)
    else:raise ValueError(stage)
    if torch.cuda.is_initialized() or not all(map(callable,syms)):
        raise RuntimeError('invalid CUDA-hidden child import closure')
    print(json.dumps(dict(outcome='W_TRUE_CUDA_HIDDEN_CHILD_IMPORT_PASS',stage=stage,
        clean_python=sys.version.split()[0],exe=sys.executable,guard=cls.__module__,
        interface=[x.__name__ for x in syms],cuda_initialized=False,weights_or_images_read=False,
        state_written=False,wall_s=time.monotonic()-t)),flush=True)


def config(original,out,device='cuda'):
    from engine.core import YAMLConfig
    from engine.edgecrafter.hybrid_encoder import HybridEncoder
    install_encoder(HybridEncoder,SRC/'engine/edgecrafter/hybrid_encoder.py')
    c=YAMLConfig(str(CFG),device=device,output_dir=str(out),resume=None,tuning=None)
    c.yaml_cfg=update_config(c.yaml_cfg,original.config_pair)
    c.reset_cfg()
    return c

def load_ids():
    p=exact(HIST/'1280-updates.jsonl',PLAN['old_1280_updates_sha256'])
    raw=[json.loads(s) for s in p.read_text().splitlines()]
    assert len(raw)==PLAN['steps'] and all(q[0]==i for i,q in enumerate(raw,1))
    return [int(x[1]) for x in raw]

def cpu_image_gate(out):
    # Native legal Train1400 only. External sole admission already ensures exclusivity.
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    old,origin=legacy()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    before=time.monotonic()
    parent,a=origin.final_from_receipt(DENSE/'train')
    assert a['final_checkpoint_sha256']==PLAN['parent_sha256']
    ident=a['identity']
    assert ident['config_sha256']==sha(CFG) and ident['train_annotation_sha256']==PLAN['train_annotation_sha256']
    c=config(origin,out,device='cpu');m=c.model
    verify_layout(m)
    m.load_state_dict(preload(old.fetch_parent(torch,parent,ident),m.state_dict()),strict=True)
    dl=c.train_dataloader
    assert len(dl.dataset)==1400
    exact(Path(c.yaml_cfg['train_dataloader']['dataset']['ann_file']),PLAN['train_annotation_sha256'])
    im,t=dl.dataset.load_item(0)
    x,lab=c.val_dataloader.dataset._transforms(im,t)
    assert tuple(x.shape)==(3,*HW) and lab['orig_size'].tolist()==list(im.size)
    with torch.inference_mode():
        prediction=decoded(torch,m.eval(),c.postprocessor.eval(),x[None],im.size,'cpu')
    assert not torch.cuda.is_initialized() and len(prediction['scores'])==300
    return dict(outcome='W_TRUE_WHOLE_MODEL_CPU_IMAGE_PASS',cpu_forward_s=time.monotonic()-before,
        original_size=list(im.size),official_train_image_id=int(lab['image_id'].item()),input_shape=list(x.shape),
        exact_parent_sha256=PLAN['parent_sha256'],train_manifest_sha256=PLAN['train_annotation_sha256'],
        raw_top300=300,cuda_initialized=False,gpu_used=False,h600_labels_read=False,test1000_read=False)

def fit(permit,out):
    assert out.is_absolute() and out.parent.is_relative_to(RUN/'runs/research')
    remaining=guarded(permit,out,'fit')
    old,origin=legacy()
    from admission_core import capture_rng_state,restore_rng_state,UPSTREAM_COMMIT
    from train_admission import verify_raw_loss_guard,seed_all
    from border_resize import install
    from formal_loop import TrainingGuard
    import torch
    assert (torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0)
            and torch.cuda.is_bf16_supported() and '5050' in torch.cuda.get_device_name(0))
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
        assert j['path']==attempt_stem(j['next_update'],j['attempt'])+'.pth'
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
        check_room(out)
        m.load_state_dict(payload['model'],strict=True)
    else:
        # Fresh adaptation is from the original Dense final EMA, never 1280-clock.
        check_room(out)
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
        restore_adamw(opt,groups,payload);ema.load_state_dict(payload['ema'])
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
    attempt=uuid4().hex
    log=out/f'updates-from-{first:05d}-{attempt}.jsonl'
    pause=Path(os.environ['MMD_PAUSE_FILE'])
    def boundary_hold(reason):
        last=json.loads(ptr.read_bytes()) if ptr.is_file() else None
        publish(out/'fit-terminal.json',dict(outcome='BOUNDARY_HOLD',reason=reason,checkpoint=last,
             actual_steps=n,matched_1280_exposure_identity=True,h600_labels_read=False,exit_code=0))
    with log.open('x',buffering=1) as f:
        while n<PLAN['steps']:
            if pause.is_file():boundary_hold('OWNER_PAUSE_BEFORE_NEW_EPOCH');return
            if n:
                last=sorted(ds[-128:] or [.363499]);cost=last[math.ceil(.9*len(last))-1]*1.2
                left=min(x for x in ENDS if x>n)-n
                if cost*left+16+480+10>remaining(0):
                    boundary_hold('NEXT_COMPLETE_BOUNDARY_AND_EXPORT_TOO_CLOSE');return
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
                    publish(out/f'prefix32-from-{first:05d}-{attempt}.json',dict(prefix_updates=32,observed_elapsed_s=sum(ds),
                        guarded_p90_s=upper,required_remaining_s=req,remaining_gpu_s=remaining()))
                    if req>remaining():raise TimeoutError('same 7569 steps do not fit original, stop without shortening')
                if n in ENDS:
                    remaining(25)
                    f.flush();os.fsync(f.fileno())
                    seal(torch,b,dict(parent_sha256=PLAN['parent_sha256'],canvas=list(HW),next_update=n,
                        next_epoch=n//1400,images=n,sampler_seed=SEED,model=m.state_dict(),ema=ema.state_dict(),
                        adamw=opt.state_dict(),base_lr=rates,param_groups=groups,rng=capture_rng_state(torch),
                        contract_sha256=sha(BASE/'contract.json'),config_sha256=config_sha),attempt=attempt,reader_timeout=min(90,remaining(20)-10))
                    break
            del loader
    guard.remove()
    assert n==ema.updates==PLAN['steps'] and guard.counts['optimizer_calls']==n-first
    final=json.loads(ptr.read_text());assert final['next_update']==PLAN['steps']
    publish(out/'fit-terminal.json',dict(outcome='COMPLETE_FROZEN_WIDE_FIT',checkpoint=final,
        recipe_sha256=sha(BASE/'contract.json'),config_sha256=config_sha,train_h600_labels_read=False,
        matched_1280_exposure_identity=True,fit_mode_ema=PLAN['steps'],exit_code=0))

if __name__=='__main__':
    if sys.argv[1:]==['--cpu-import-check']:
        cpu_import_check('fit');raise SystemExit(0)
    p=argparse.ArgumentParser();p.add_argument('--permit',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();fit(a.permit,a.out)
