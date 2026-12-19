"""Opt-in short ECDet-X expert fit, using the real native setup/loader/criterion loop."""
import argparse
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

from context import bind_train_dataset
from preflight import ANN, ANN_SHA
from checkpoint import announce,independent,publish,save

HERE=Path(__file__).resolve().parent
PARENT=Path('runs/research/ecdet_x_migration_20261209')
ORIG_SOURCE=PARENT/'source-guarded-04/ecdetseg'
SCRIPTS=PARENT/'formal-scripts-07'
CFG=PARENT/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
PTH=PARENT/'formal-final-20261209a/final.pth'
PROJECT_LOCK=Path('runs/ops/mmd-next-stage-20261209.gpu.lock')
PHYSICAL=(12,0)
STEPS,PER_EPOCH=1400,700
ARM=('ORDINARY','CONTEXT')


def hash_file(path):
    h=sha256()
    with path.open('rb') as f:
        for g in iter(lambda:f.read(1<<20),b''):h.update(g)
    return h.hexdigest()


def json_atomic(path,x):
    p=path.with_suffix('.draft')
    b=(json.dumps(x,indent=2,allow_nan=False)+'\n').encode()
    with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    os.link(p,path);p.unlink()
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def fraction(u):
    if not 0<=u<STEPS:raise ValueError('fixed 1400 updates')
    if u<100:return .2+.8*u/99
    return .50+.25*(1+math.cos(math.pi*(u-100)/(STEPS-101)))


class Schedule:
    def __init__(self, base):self.base=base
    def install_first(self, opt):
        for g,b in zip(opt.param_groups,self.base):g['lr']=b*fraction(0)
    def step(self, completed_zero_based, opt):
        u=min(STEPS-1,completed_zero_based+1)
        for g,b in zip(opt.param_groups,self.base):g['lr']=b*fraction(u)
        return opt


def contract():
    return json.loads((HERE/'train_contract.json').read_text())


def asset_files(root):
    return dict(config=root/CFG,annotations=root/ANN,initialization=root/PTH,source=root/ORIG_SOURCE)


def check_assets(root):
    a=asset_files(root);c=contract()
    assert hash_file(a['config'])==c['original_config_sha256']
    assert hash_file(a['annotations'])==ANN_SHA
    assert a['initialization'].stat().st_size==799575106
    path=a['source']/'engine/solver/ec_engine.py'
    assert path.is_file() and 'def train_one_epoch' in path.read_text()
    receipt=json.loads((root/PARENT/'source-guarded-04/prepare_source_receipt.json').read_text())
    assert receipt['source_commit']==c['source_commit']
    # No weights are opened here; check confirms the selected file, not actual loading.
    print(json.dumps(dict(config_hash_checked=True,legal_train1400_hash_checked=True,endpoint_bytes=a['initialization'].stat().st_size,
        endpoint_hash_checked=False,native_source=receipt['source_commit'],gpu=0,forward=False,fit=False)))


def cap_guard(deadline,torch,reserved):
    if time.monotonic()>deadline-8:raise TimeoutError('fixed phase budget')
    if torch.cuda.max_memory_reserved()>reserved:raise MemoryError('approved CUDA reserved cap')


def fit(root,arm,out,permit):
    from runtime import LIMIT,gpu_child,parent_verified
    from revised_budget import bounded_projection
    c=contract()
    z=json.loads(permit.read_text())
    assert (arm in ARM and z['arm']==arm and z['scope']==c['scope'] and z['contract_sha256']==hash_file(HERE/'train_contract.json')
        and z['context_source_sha256']==hash_file(HERE/'context.py') and z['fit_source_sha256']==hash_file(Path(__file__))
        and re.fullmatch(r'Sentinel_[a-f0-9]{32}',z['owner_approval']) and z['output']==str(out)
        and 0<z['fit_seconds']<=LIMIT['gpu_seconds'] and z['explicit_gpu_authorization'] is True)
    assert os.getenv('INVOCATION_ID') and os.getenv('CUDA_VISIBLE_DEVICES')=='0' and out.parent.is_dir()
    cg=Path('/sys/fs/cgroup')/next(s[3:].lstrip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    assert cg.name==os.environ.get('MMD_EXPERT_GPUUNIT') and cg.name in (z['expected_unit'],z['expected_unit'].replace('.service','-r1.service'))
    assert (cg/'memory.swap.max').read_text().strip()=='0'
    assert 0<int((cg/'memory.max').read_text())<=c['proposed_hard_limit']['memory_bytes']
    gpu_child(root,out.parent.parent)
    check_assets(root)
    a=asset_files(root);sp=root/SCRIPTS
    parent_verified(root,out.parent.parent)
    sys.path[:0]=[str(a['source']),str(sp),str(root)]
    import numpy as np
    import torch
    from engine.core import YAMLConfig
    from engine.solver.ec_engine import train_one_epoch
    from formal_loop import TrainingGuard
    from pretrained_init import ema_updates_only_after_optimizer_step
    from train_formal import capture_formal_rng,restore_formal_rng,verify_raw_loss_guard
    proof=verify_raw_loss_guard(a['source'],root/PARENT/'source-guarded-04/prepare_source_receipt.json')
    assert proof['criterion_sha256']=='561e20b547f88937a875cd4553e517b20fbd558a826b7c0bf0edaa42af0d3e26'
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==PHYSICAL and torch.cuda.is_bf16_supported()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_autocast_dtype('cuda',torch.bfloat16)
    reserved=c['proposed_hard_limit']['max_reserved_cuda_bytes']
    torch.cuda.set_per_process_memory_fraction(reserved/torch.cuda.get_device_properties(0).total_memory)
    end=float(os.environ['MMD_EXPERT_CUMULATIVE_DEADLINE'])
    assert 0<end-time.monotonic()<=z['fit_seconds']
    seq=time.monotonic()
    seed=c['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    cfg=YAMLConfig(str(a['config']))
    cfg.yaml_cfg['output_dir']=str(out)
    cfg.yaml_cfg['train_dataloader']['dataset']['ann_file']=str(a['annotations'])
    cfg.yaml_cfg['train_dataloader']['dataset']['img_folder']=str(root/'datasets/Train2000/visible')
    cfg.yaml_cfg['train_dataloader']['persistent_workers']=False
    tr=cfg.yaml_cfg['train_dataloader']['dataset']['transforms']
    action=c['native_shared_transforms'];tr['ops']=[op for op in tr['ops'] if op['type'] in set(action)]
    assert [op['type'] for op in tr['ops']]==action
    tr['mosaic_prob']=0.;tr['mosaic_epoch']=0
    out.mkdir(mode=0o700,exist_ok=True)
    latest=out/'latest.pth'
    e0=0; prior=None
    if latest.exists():
        prior=announce(out,arm,independent(latest,arm)); e0=prior['epoch']
        if e0==2 and (out/'complete.json').exists():
            done=json.loads((out/'complete.json').read_text())
            assert done['checkpoint_sha256']==prior['checkpoint_sha256'] and done['updates']==STEPS
            return
    else:
        assert not any(out.glob('epoch-*.pth')),'missing actual roll but historic endpoint exists; do not rerun'
    model=cfg.model
    d=torch.load(latest if e0 else a['initialization'],map_location='cpu',mmap=True,weights_only=True)
    if not e0:assert (d['last_epoch'],d['ema']['updates'],len(d['ema']['module']))==(49,35000,775)
    model.load_state_dict(d['model'] if e0 else d['ema']['module'],strict=True)
    if not e0:del d
    model.cuda()
    criterion=cfg.criterion.cuda();opt=cfg.optimizer;ema=cfg.ema.to('cuda')
    assert not opt.state and int(ema.updates)==0 and [len(x['params']) for x in opt.param_groups]==[56,109,131,229,6,5]
    assert all(a is b for a,b in zip(model.parameters(),cfg.model.parameters()))
    base=c['base_learning_rates'];orig=[float(x['lr']) for x in opt.param_groups]
    assert all(math.isclose(4*b,a,rel_tol=0,abs_tol=1e-15) for a,b in zip(orig,base))
    schedule=Schedule(base);schedule.install_first(opt)
    loader=cfg.train_dataloader;ds=loader.dataset
    assert len(ds)==1400 and len(loader)==PER_EPOCH and loader.batch_size==2 and not loader.persistent_workers and not ds.return_masks
    assert ds._transforms.mosaic_prob==0 and loader.collate_fn.mixup_prob==0
    assert cfg.ema.decay==.9999 and cfg.ema.warmups==1000 and cfg.ema.start==0
    # Explicit independent generator shared by the two separate process recipes.
    loader.generator=torch.Generator().manual_seed(seed)
    if hasattr(loader.sampler,'generator'):loader.sampler.generator=loader.generator
    bind_train_dataset(ds,expert=(arm=='CONTEXT'))
    class R:
        train_dataloader=loader
    if e0:
        opt.load_state_dict(d['optimizer']);ema.load_state_dict(d['ema'])
        restore_formal_rng(d['rng'],R,torch)
        assert loader.sampler.generator is loader.generator
        assert ema.updates==e0*PER_EPOCH
        assert [g['lr'] for g in opt.param_groups]==prior['next_lr']
        del d
    guard=TrainingGuard(torch,model,criterion,opt,max_norm=.1,expect_loss_dtype=torch.float32).install()
    start_work=None; ticks=[]; projection_stop=False
    def budget(*_):
        cap_guard(end,torch,reserved)
        if projection_stop:
            raise TimeoutError('measured warm intervals plus both frozen exports/saves exceed revised cumulative allowance')
    opt.register_step_pre_hook(budget)
    def timed(*_):
        nonlocal projection_stop
        if len(ticks)>=32:return
        # Post-AdamW: these are real updates in the frozen 1,400-step arm.
        # The previous update's EMA work is included by the next timestamp.
        ticks.append(time.monotonic())
        if len(ticks)==32:
            p=bounded_projection(ticks,start_work,arm,e0,end)
            publish(out/f'projected-budget-epoch-{e0+1}.json',p)
            print('FORMAL_PREFIX_BUDGET',json.dumps(p),flush=True)
            projection_stop=p['outcome']!='WITHIN_PROJECTED_SCOPE'
    opt.register_step_post_hook(timed)
    with ema_updates_only_after_optimizer_step(ema,opt) as cnt:
        start_work=time.monotonic()
        for e in range(e0,2):
            loader.set_epoch(e)
            stats=train_one_epoch(True,schedule,model,criterion,loader,opt,torch.device('cuda'),e,
                  max_norm=.1,print_freq=100,ema=ema,scaler=torch.amp.GradScaler('cuda',enabled=False))
            assert cnt['optimizer_steps']==cnt['ema_updates']==(e+1-e0)*PER_EPOCH
            assert ema.updates==(e+1)*PER_EPOCH
            proof=save(torch,out,arm,e+1,dict(last_epoch=e,model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                       rng=capture_formal_rng(R,torch),next_update=(e+1)*PER_EPOCH,
                       schedule='fixed: index equals next_update',base_learning_rates=base,arm=arm,
                       contract_sha256=z['contract_sha256'],parent_sha256=c['initialization_file_sha256']))
            announce(out,arm,proof,dict(stats=stats,elapsed_s=time.monotonic()-seq,
                         peak_reserved=torch.cuda.max_memory_reserved(),first_steps=guard.first_step_records))
            cap_guard(end,torch,reserved)
    final=json.loads((out/'epoch-2.json').read_text())
    publish(out/'complete.json',dict(outcome='TWO_EPOCH_FINAL_EMA_COMPLETE_NO_H600_READ',
              exit_code=0,checkpoint_sha256=final['checkpoint_sha256'],updates=STEPS,ema=STEPS,
              test1000_read=False,fit_arm=arm,peak_reserved=torch.cuda.max_memory_reserved()))


def main():
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest='mode',required=True)
    a=s.add_parser('assets');a.add_argument('root',type=Path)
    a=s.add_parser('fit');a.add_argument('root',type=Path);a.add_argument('arm',choices=ARM);a.add_argument('out',type=Path);a.add_argument('permit',type=Path)
    g=p.parse_args()
    if g.mode=='assets':check_assets(g.root.resolve())
    else:fit(g.root.resolve(),g.arm,g.out.resolve(),g.permit.resolve())

if __name__=='__main__':main()
