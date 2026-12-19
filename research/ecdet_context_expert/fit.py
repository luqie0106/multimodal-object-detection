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


def cap_guard(remaining, torch, reserved, first_started=None, steps=None):
    if time.monotonic()>remaining-8:raise TimeoutError('fixed phase budget')
    if torch.cuda.max_memory_reserved()>reserved:raise MemoryError('approved CUDA reserved cap')
    if first_started is not None and steps==32:
        avg=(time.monotonic()-first_started)/steps
        if time.monotonic()+avg*(STEPS-32)*1.2+35>remaining:
            raise TimeoutError('first32 projects above remaining fit allowance; do not change dose')


def fit(root,arm,out,permit):
    c=contract()
    z=json.loads(permit.read_text())
    assert (arm in ARM and z['arm']==arm and z['scope']==c['scope'] and z['contract_sha256']==hash_file(HERE/'train_contract.json')
        and z['context_source_sha256']==hash_file(HERE/'context.py') and z['fit_source_sha256']==hash_file(Path(__file__))
        and re.fullmatch(r'Sentinel_[a-f0-9]{32}',z['owner_approval']) and z['output']==str(out)
        and 0<z['fit_seconds']<=c['proposed_hard_limit']['gpu_seconds'] and z['explicit_gpu_authorization'] is True)
    assert os.getenv('INVOCATION_ID') and os.getenv('CUDA_VISIBLE_DEVICES')=='0' and out.parent.is_dir() and not out.exists()
    cg=Path('/sys/fs/cgroup')/next(s[3:].lstrip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    assert cg.name==z['expected_unit'] and (cg/'memory.swap.max').read_text().strip()=='0'
    assert 0<int((cg/'memory.max').read_text())<=c['proposed_hard_limit']['memory_bytes']
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat((root/PROJECT_LOCK).stat(),os.fstat(fd))
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_assets(root)
    a=asset_files(root);sp=root/SCRIPTS
    assert hash_file(a['initialization'])==c['initialization_file_sha256']
    sys.path[:0]=[str(a['source']),str(sp),str(root)]
    import numpy as np
    import torch
    from engine.core import YAMLConfig
    from engine.solver.ec_engine import train_one_epoch
    from formal_loop import TrainingGuard,atomic_torch_save
    from pretrained_init import ema_updates_only_after_optimizer_step
    from train_formal import capture_formal_rng, verify_raw_loss_guard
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
    model=cfg.model
    d=torch.load(a['initialization'],map_location='cpu',mmap=True,weights_only=True)
    assert (d['last_epoch'],d['ema']['updates'],len(d['ema']['module']))==(49,35000,775)
    model.load_state_dict(d['ema']['module'],strict=True)
    del d
    model.cuda()
    criterion=cfg.criterion.cuda();opt=cfg.optimizer;ema=cfg.ema.to('cuda')
    assert not opt.state and int(ema.updates)==0 and len(opt.param_groups)==6 and all(a is b for a,b in zip(model.parameters(),cfg.model.parameters()))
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
    out.mkdir(mode=0o700)
    guard=TrainingGuard(torch,model,criterion,opt,max_norm=.1,expect_loss_dtype=torch.float32).install()
    start_work=None
    def budget(*_):
        cap_guard(end, torch, reserved, first_started=start_work, steps=guard.counts['optimizer_calls'])
    opt.register_step_pre_hook(budget)
    class R:
        train_dataloader=loader
    with ema_updates_only_after_optimizer_step(ema,opt) as cnt:
        start_work=time.monotonic()
        for e in range(2):
            loader.set_epoch(e)
            stats=train_one_epoch(True,schedule,model,criterion,loader,opt,torch.device('cuda'),e,
                  max_norm=.1,print_freq=100,ema=ema,scaler=torch.amp.GradScaler('cuda',enabled=False))
            assert cnt['optimizer_steps']==cnt['ema_updates']==ema.updates==(e+1)*PER_EPOCH
            chk=out/f'epoch-{e+1}.pth'
            atomic_torch_save(dict(last_epoch=e,model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                 rng=capture_formal_rng(R,torch),next_update=(e+1)*PER_EPOCH,
                 schedule='fixed: index equals next_update',base_learning_rates=base,arm=arm,
                 contract_sha256=z['contract_sha256'],parent_sha256=c['initialization_file_sha256']),chk,torch)
            reread=torch.load(chk,map_location='cpu',mmap=True,weights_only=True)
            assert reread['next_update']==(e+1)*PER_EPOCH and reread['ema']['updates']==(e+1)*PER_EPOCH and len(reread['optimizer']['state'])>0
            del reread
            json_atomic(out/f'epoch-{e+1}.json',dict(epoch=e+1,train_metrics=stats,checkpoint_sha256=hash_file(chk),
                lr=[g['lr'] for g in opt.param_groups],elapsed_s=time.monotonic()-seq,peak_reserved=torch.cuda.max_memory_reserved()))
            cap_guard(end,torch,reserved)
    json_atomic(out/'complete.json',dict(outcome='TWO_EPOCH_FINAL_EMA_COMPLETE_NO_H600_READ',
              exit_code=0,checkpoint_sha256=hash_file(out/'epoch-2.pth'),updates=STEPS,ema=STEPS,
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
