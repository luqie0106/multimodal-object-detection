"""Run the F_A formal executable with the sole training-only §B addition.

The original Trainer/loop remain authoritative. The inherited old validation
contract is replaced with a verified A-only contract and B-only terminal export.
"""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

from dense_head import create, auxiliary
from dense_idle_order import OrderedGPU, prove_lock, prove_self

ROOT=Path.cwd()
RUN=ROOT/'runs/research'
OUT=Path(__file__).resolve().parent
C3=RUN/'c3r-20261214a'
EC=RUN/'ecdet_x_migration_20261209'
SRC=EC/'source-guarded-04/ecdetseg'
CFG=C3/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
B=C3/'B.json'
A=C3/'A.json'
SPLIT=C3/'split.json'
# Charge both preceding failures and reserve diagnostic/control overhead.
PRIOR_GPU_LOCK_UPPER_S=10.419539
PRIOR_CPU_S=9.499818
PRIOR_QUEUE_WALL_S=12.671540
PRIOR_BYTES=745472
CONTROL_CPU_S=30.
CONTROL_WALL_S=80.
CONTROL_BYTES=2097152
CPU_LIMIT=18000.-PRIOR_CPU_S-CONTROL_CPU_S
GPU_TRAIN=9584.
GPU_EXPORT=300.
RESERVED=int(6.6*2**30)
DISK=8*2**30-PRIOR_BYTES-CONTROL_BYTES
WALL=int(12300-PRIOR_QUEUE_WALL_S-CONTROL_WALL_S)
UNIT='mmd-ecdet-dense-a700-20261216a-mosaiclog.service'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
CFG_FILES=('dataset/coco.yml','ecdet/ecdet.yml','ecdet/ecdet_x_tx_1024_mmd.yml','ecdet/ecdet_x_tx_1024_mmd_formal.yml')
MOTHER_SHA='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
sys.path[:0]=[str(C3/'formal'),str(ROOT)]

import train_formal as tf
from ecdet_adapter import native_to_rows
from formal_loop import atomic_torch_save

HOME=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
GPU_START=None
def cpu():
    return int(dict(x.split() for x in (HOME/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6

def write(p,value):
    tf.atomic_json(OUT/p,value)

def disk():
    return sum(p.stat().st_blocks*512 for p in OUT.rglob('*') if p.is_file())

def interrupted(_signal,_frame):
    raise TimeoutError('Phase GPU time cap or service wall cap reached')

def validate_recipe():
    expected=json.loads((OUT/'source_inputs.json').read_text())
    for path,sha in expected.items():
        file=ROOT/path
        assert len(sha)==64 and tf.sha256(file)==sha, path
    contract=json.loads(SPLIT.read_text())
    assert contract['ann_hash']['A']==tf.sha256(A)
    old=json.loads((C3/'fa/run_receipt.json').read_text())['attempts'][-1]
    assert old['status']=='passed' and old['resume_checkpoint'] is None
    assert old['source_commit']==tf.SOURCE_COMMIT and old['config_sha256']==tf.sha256(CFG)
    assert old['final_checkpoint_sha256']==MOTHER_SHA and old['amp_dtype']=='bfloat16'
    assert old['data_contract']['train']['sha256']==contract['ann_hash']['A']
    assert old['ema_step_guard']==dict(optimizer_steps=17500,ema_updates=17500,ema_calls_without_step=0)
    audit=old['loop_summary']['guard_counts_this_attempt']
    assert audit['batch_attempts']==17500==audit['optimizer_calls'] and audit['zero_lr_optimizer_calls']==1
    aa=json.loads(A.read_text())
    assert len(aa['images'])==700 and len(aa['annotations'])==5093
    names=[x['file_name'] for x in aa['images']]
    assert len(set(names))==700
    assert old['data_contract']['train_manifest_sha256']==tf.sha256(C3/'A-manifest.txt')
    assert names==(C3/'A-manifest.txt').read_text().splitlines()
    d=ROOT/'datasets/Train2000/visible'
    assert all(name==Path(name).name and (d/name).is_file() for name in names)
    admitted=json.loads((RUN/'a700-dense-static-20261216a/result.json').read_text())
    assert admitted['status']=='SUPPORT_PASS' and admitted['whole_denominator_GT']==5093
    assert all(admitted['gate_checks'].values()) and admitted['A_sha256']==contract['ann_hash']['A']
    write('input_receipt.json',dict(formal_identity=old['identity'],F_A_SHA256=MOTHER_SHA,
        old_endpoint_only=True,actual_seed=46,auxiliary_cpu_seed=46,sources=expected,static_gate=admitted['gate_checks']))
    return old, names

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['DENSE_SOURCE']
    assert (HOME/'memory.max').read_text().strip()==str(10*2**30)
    assert (HOME/'memory.swap.max').read_text().strip()=='0'
    old,names=validate_recipe()
    write('recovery-accounting.json',dict(prior_cpu_s=PRIOR_CPU_S,
        prior_service_s=PRIOR_GPU_LOCK_UPPER_S,prior_queue_wall_s=PRIOR_QUEUE_WALL_S,
        prior_lock_s_upper=PRIOR_GPU_LOCK_UPPER_S,prior_bytes=PRIOR_BYTES,
        control_cpu_s=CONTROL_CPU_S,control_wall_s=CONTROL_WALL_S,control_bytes=CONTROL_BYTES,
        headroom_train_s=GPU_TRAIN,headroom_export_s=GPU_EXPORT,
        headroom_cpu_s=CPU_LIMIT,headroom_wall_s=WALL,headroom_disk_bytes=DISK))
    signal.signal(signal.SIGALRM,interrupted)
    from train_admission import require_gpu_idle_snapshot
    old_load=tf.load_solver
    old_init=tf.initialize_fresh_solver
    old_fit=tf.formal_fit

    def mark_acquired():
        global GPU_START
        GPU_START=time.monotonic()
        signal.alarm(int(GPU_TRAIN))

    def cuda_limit():
        import torch
        free,total=torch.cuda.mem_get_info()
        assert free>=RESERVED
        torch.cuda.set_per_process_memory_fraction(RESERVED/total)
        return dict(free_bytes=free,total_bytes=total,max_reserved_bytes=RESERVED)

    gate=OrderedGPU(native_lock=tf.acquire_gpu_lock,native_snapshot=tf.gpu_snapshot,
        native_guard=require_gpu_idle_snapshot,prove_owner=lambda exe:prove_self(UNIT,exe),
        prove_fd=lambda fd,path:prove_lock(fd,path,LOCK),mark_acquired=mark_acquired,
        cuda_limit=cuda_limit,emit=lambda x:write('cuda-idle-order.json',x))

    def load(source, config, output, resume):
        assert resume is None and source==SRC and config==CFG
        cfg,solver=old_load(source,config,output,resume)
        from engine.misc import dist_utils
        assert not dist_utils.is_dist_available_and_initialized()
        # Do not instantiate H600 even for unused evaluator setup. Preserve the
        # actual order of all native training object constructors.
        cfg.yaml_cfg.pop('val_dataloader')
        cfg.yaml_cfg.pop('evaluator')
        def train():
            solver._setup()
            solver.optimizer=cfg.optimizer
            solver.optimizer_base_lrs=tuple(g['lr'] for g in solver.optimizer.param_groups)
            solver.lr_scheduler=cfg.lr_scheduler
            solver.lr_warmup_scheduler=cfg.lr_warmup_scheduler
            solver.train_dataloader=dist_utils.warp_loader(cfg.train_dataloader, shuffle=cfg.train_dataloader.shuffle)
            solver.val_dataloader=None
            solver.evaluator=None
        solver.train=train
        box['solver']=solver
        return cfg,solver

    def contract(cfg, source):
        tr=cfg.yaml_cfg['train_dataloader']
        assert source==SRC and Path(tr['dataset']['ann_file'])==A
        assert tr['total_batch_size']==2 and tr['num_workers']==2 and tr['shuffle'] and tr['drop_last']
        assert cfg.yaml_cfg['eval_spatial_size']==[1024,1024]
        assert cfg.epochs==50 and cfg.warmup_iter==2000 and cfg.flat_epoch==24 and cfg.lr_gamma==.5
        assert cfg.yaml_cfg['num_classes']==12 and cfg.yaml_cfg['remap_mscoco_category'] is False
        assert not {'val_dataloader','evaluator'}&cfg.yaml_cfg.keys()
        # Retain native receipt field structure while explicitly denying a
        # holdout read. Identity-only inert values are not a label claim.
        return dict(train=dict(sha256=tf.sha256(A)), validation=dict(path=str(B),sha256=None),
                    train_manifest_sha256=tf.sha256(C3/'A-manifest.txt'), h600_manifest_sha256=None,
                    no_validation_during_training=True, B700_terminal_export_only=True)

    def init(solver,weights):
        import torch
        base=old_init(solver,weights)
        receipt=old['initialization']
        for k in ('model_state_sha256','ema_initial_state_sha256','loaded_state_names','fresh_class_head_shapes',
                  'fresh_resolution_buffers','optimizer_group_audit','target_state_entries'):
            assert base[k]==receipt[k], f'F_A baseline initialization mismatch: {k}'
        assert len(solver.optimizer.param_groups)==6 and not solver.optimizer.state
        history=solver.train_dataloader
        assert len(history)==350 and str(type(history.sampler).__name__)=='RandomSampler'
        assert history.batch_size==2 and bool(history.shuffle) and history.drop_last and history.num_workers==2
        ids=json.loads(A.read_text())['images']
        assert list(history.dataset.ids)==sorted(int(q['id']) for q in ids)
        assert history.dataset._transforms.stop_epoch==48
        assert base['ema_initial_updates']==0 and base['parameter_coverage']['compatible_nonhead_parameter_coverage']==1.
        # Isolate auxiliary initialization from Python, NumPy and native
        # CPU/GPU generator state. CPU default generator restored on exit.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(46)
            aux=create(torch)
        aux.to(solver.device)
        box['native_keys']=set(solver.model.state_dict())
        solver.model.add_module('dense_aux',aux)
        solver.ema.module.add_module('dense_aux',deepcopy(aux).eval().requires_grad_(False))
        for name,p in aux.named_parameters():
            group=5 if name.endswith('.bias') or name.startswith('2.') else 4
            g=solver.optimizer.param_groups[group]
            assert g['lr']==5e-4 and g['weight_decay']==(0. if group==5 else .000125)
            g['params'].append(p)
        actual=[id(p) for g in solver.optimizer.param_groups for p in g['params']]
        assert len(actual)==len(set(actual)) and set(actual)=={id(p) for p in solver.model.parameters() if p.requires_grad}
        box['torch']=torch
        box['train_audit']=install(solver, aux, torch, base, old, names)
        return base

    def fit(solver,**kwargs):
        from train_admission import configure_formal_scheduler
        def schedule(s):
            receipt=configure_formal_scheduler(s)
            assert receipt==old['loop_summary']['scheduler']
            opt_step=s.lr_scheduler.step
            def after(step, optimizer):
                result=opt_step(step,optimizer)
                box['train_audit'](int(step)+1)
                return result
            s.lr_scheduler.step=after
            return receipt
        result=old_fit(solver,scheduler_fn=schedule,**kwargs)
        counts=result['guard_counts_this_attempt']
        assert result['epochs_completed_this_attempt']==50 and counts['batch_attempts']==17500
        assert counts['optimizer_calls']==17500 and counts['zero_lr_optimizer_calls']==1 and solver.ema.updates==17500
        return result

    def export(module,post,val_loader,ann,out_dir,*,torch,repo_root,**kw):
        assert ann==B and val_loader is None and not kw
        trained=time.monotonic()-GPU_START
        limit=min(GPU_EXPORT,GPU_TRAIN+GPU_EXPORT-trained)
        assert trained<=GPU_TRAIN and limit>0
        signal.alarm(int(limit))
        native={k:v for k,v in module.state_dict().items() if not k.startswith('dense_aux.')}
        assert set(native)==box['native_keys']
        delattr(module,'dense_aux')
        module.load_state_dict(native,strict=True)
        assert disk()+256*2**20<DISK and cpu()<CPU_LIMIT-180
        path=OUT/'final-native-ema.pth'
        atomic_torch_save(dict(ema={'module':native,'updates':17500},last_epoch=49,
             source=os.environ['DENSE_SOURCE'],B_only=True),path,torch)
        receipt=b_export(module,post,torch)
        receipt.update(trained_lock_s=trained,export_lock_s=time.monotonic()-GPU_START-trained,
                       native_ema_sha256=tf.sha256(path),native_ema_path=str(path))
        assert receipt['export_lock_s']<=GPU_EXPORT
        write('export.json',receipt)
        signal.alarm(0)
        return receipt
    box={}
    tf.acquire_gpu_lock=gate.acquire
    tf.gpu_snapshot=gate.snapshot
    tf.load_solver=load
    tf.data_contract=contract
    tf.initialize_fresh_solver=init
    tf.formal_fit=fit
    tf.run_export=export
    sys.argv=[sys.argv[0],'--source-root',str(SRC),'--source-patch-receipt',str(SRC.parent/'prepare_source_receipt.json'),
              '--config',str(CFG),'--pretrained-checkpoint',str(EC/'ecdet_x_o3652coco.pth'),'--output-dir',str(OUT/'train')]
    return tf.main()

def log_source_ids(targets):
    # Native COCO exposes [id]; Mosaic cats per-image IDs in quadrant order.
    # Pure first-20 telemetry: preserve target order, duplicates and all IDs.
    rows=[]
    for t in targets:
        value=t['image_id'].detach().cpu()
        ids=value.tolist()
        if value.ndim==0:
            ids=[ids]
        if value.ndim not in (0,1) or not isinstance(ids,list) or not ids or any(
                type(i) is not int or i<0 for i in ids):
            raise TypeError('Unrecognized native image_id shape or type in Dense telemetry')
        rows.append(ids)
    return rows

def install(solver,aux,torch,base,old,names):
    feat=None
    step=0
    held=[]
    ctr=Counter()
    start2=None
    label_batches=[]
    histories=[]
    phase_t=[]
    delta={}
    selected={k:p for k,p in solver.model.named_parameters() if p.requires_grad}
    enc=next((k,p) for k,p in selected.items() if k.startswith('encoder.') and '.conv.weight' in k)
    dec=next((k,p) for k,p in selected.items() if k.startswith('decoder.dec_score_head') and p.ndim==2)
    add=('dense_aux.4.weight',aux[-1].weight)
    watches=(enc,dec,add)
    assert len(solver.train_dataloader.dataset.ids)==len(names)
    def norm(grads):
        return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x.float())
                   for x in grads if x is not None])).item())
    def encoder(_mod,_input,output):
        nonlocal feat
        assert feat is None
        feat=tuple(output)
    def plus(_mod,args,_kwargs,losses):
        nonlocal feat
        assert feat is not None and len(args)==2
        loss,counts=auxiliary(torch,aux,feat,args[1])
        assert 'loss_dense_aux' not in losses
        if step < 20:
            ctr.update(counts)
            label_batches.append(log_source_ids(args[1]))
            if step==0:
                # Same quantities at the actual three-tensor fanout before
                # their gradients are combined and jointly clipped.
                parts={}
                a=torch.autograd.grad(loss,(*feat,enc[1],add[1]),retain_graph=True,allow_unused=False)
                b=torch.autograd.grad(sum(losses.values()),feat,retain_graph=True,allow_unused=True)
                parts.update(aux_encoder_output=norm(a[:3]),native_encoder_output=norm(b),
                             aux_encoder_weight=norm(a[3:4]),aux_head_weight=norm(a[4:]))
                assert all(v>0 and v<float('inf') for v in parts.values())
                delta.update(preclip_gradients_actual=parts,encoder_weight=enc[0],classification_weight=dec[0])
        feat=None
        return {**losses,'loss_dense_aux':loss}
    def before(opt,_args,_kwargs):
        if step < 3:
            lr=[g['lr'] for g in opt.param_groups]
            assert lr==old['loop_summary']['first_optimizer_calls'][step]['lr_by_group']
        if step in (0,1,19):
            held[:]=[p.detach().clone() for _,p in watches]
    def updated(_op,_args,_kwargs):
        if held:
            effective={k:int(torch.count_nonzero(p.detach()!=q).item())
                       for (k,p),q in zip(watches,held)}
            held.clear()
            histories.append(dict(update=step+1,changed_elements=effective))
    def remaining(finished,core_limit_s=CPU_LIMIT-60):
        nonlocal step, start2
        assert finished==step+1 and solver.ema.updates==finished
        step=finished
        if finished==3:
            start2=(time.monotonic(),cpu())
        if finished<=20:
            phase_t.append(time.monotonic()-GPU_START)
        if finished==20 or finished%350==0:
            wall=time.monotonic()-GPU_START
            core=cpu()
            reserved=torch.cuda.max_memory_reserved()
            assert reserved<=RESERVED and disk()<DISK and wall<GPU_TRAIN and core<core_limit_s
        if finished==20:
            assert ctr['positive_sites']>0 and ctr['all_gt']>=ctr['all_one']>=ctr['all_two']>0
            assert all(v>0 for v in histories[0]['changed_elements'].values()), histories[0]
            assert all(v==0 for v in histories[1]['changed_elements'].values()), histories[1]
            assert start2 is not None
            per_batch=(time.monotonic()-start2[0])/17
            per_cpu=(core-start2[1])/17
            # 20% allowance after the real steady-state prefix and true
            # historical checkpoint/epoch overhead; neither repeats steps.
            projected=wall+1.2*((17500-20)*per_batch+100)
            projected_cpu=core+1.2*((17500-20)*per_cpu+240)
            good=projected<=GPU_TRAIN and projected_cpu<core_limit_s
            write('20-step-admission.json',dict(pass_runtime=good,cpu_s=core,wall_s=wall,steps=20,
                ema_steps=int(solver.ema.updates),lr_hash_expected=old['config_sha256'],covered=ctr,
                **delta,changes=histories,labels=label_batches,
                label_schema='iteration,target,ordered_native_image_id',
                label_source_count_histogram=dict(Counter(len(t) for b in label_batches for t in b)),
                weights_initial_sha=base['model_state_sha256'],
                batch_end_times=phase_t,expected_GPU_train_s=projected,expected_CPU_s=projected_cpu,
                reserved=reserved,allocated=torch.cuda.max_memory_allocated(),
                loader_generator=type(solver.train_dataloader.generator).__name__))
            if not good:
                raise RuntimeError("Projected training exceeds approved GPU or CPU budget; stop at real step 20")
        if finished%350==0:
            # Span may get quicker after mosaic exits; during mosaic reject a
            # demonstrated hard impossibility, not a single slow first batch.
            with (OUT/'epoch_budget.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=finished,gpu_train_s=wall,cpu_s=core,reserved=reserved,disk_bytes=disk()))+'\n')
    solver.model.encoder.register_forward_hook(encoder)
    solver.criterion.register_forward_hook(plus,with_kwargs=True)
    solver.optimizer.register_step_pre_hook(before)
    solver.optimizer.register_step_post_hook(updated)
    return remaining


def b_export(module,post,torch):
    from engine.core import YAMLConfig
    cfg=YAMLConfig(str(CFG),device='cuda',resume=None,tuning=None)
    cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']=str(B)
    cfg.yaml_cfg.pop('evaluator')
    assert Path(cfg.yaml_cfg['val_dataloader']['dataset']['ann_file'])==B
    assert tf.sha256(B)==json.loads(SPLIT.read_text())['ann_hash']['B']
    manifest=json.loads(B.read_text())
    assert len(manifest['images'])==700
    names={int(i['id']):i for i in manifest['images']}
    seen=set()
    raw={}
    post.eval();module.eval()
    started=time.monotonic()
    with torch.inference_mode():
        for input,targets in cfg.val_dataloader:
            assert tuple(input.shape)==(1,3,1024,1024) and len(targets)==1
            s=int(targets[0]['image_id'].item())
            assert s not in seen
            im=names[s]
            w,h=im['width'],im['height']
            assert targets[0]['orig_size'].tolist()==[w,h]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=module(input.cuda())
            p=y['pred_logits'].float(); xy=y['pred_boxes'].float()
            assert p.shape==(1,300,12) and xy.shape==(1,300,4)
            scores,flat=p.sigmoid().flatten(1).topk(300,dim=-1)
            result=post(dict(pred_logits=p,pred_boxes=xy),torch.tensor([[w,h]],device='cuda',dtype=torch.float32))[0]
            assert torch.equal(result['labels'],flat[0]%12) and torch.equal(result['scores'],scores[0])
            stem=Path(im['file_name']).stem
            assert stem not in raw
            raw[stem]=native_to_rows(result,w,h)
            seen.add(s)
    torch.cuda.synchronize()
    assert seen==set(names) and len(raw)==700
    write('B-native.json',dict(rows=raw))
    return dict(domain='B700',images=len(raw),rows=sum(map(len,raw.values())),
        inference_s=time.monotonic()-started,native_sha256=tf.sha256(OUT/'B-native.json'),
        reserved=torch.cuda.max_memory_reserved(),no_H600=True,no_Test1000=True)

if __name__=='__main__':
    raise SystemExit(main())
