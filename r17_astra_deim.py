"""Independent R17 DEIMv2 tail preparation and future authorized execution.

No CUDA or model forward in cpu_check. Existing R15 files are read-only dependencies.
The draft JSON is a proposal: GPU commands additionally require a hash-bound approval.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.partial')
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    partial.replace(path)


def plan(path, resolution=None):
    p = read(path)
    if resolution is not None:
        p['imgsz'] = resolution
    if (p['schema'] != 'mmd-r17-astra-deim-tail-v1' or p['imgsz'] not in (1024, 1280)
            or p['epochs'] != 20 or p['parent_epoch'] != 100 or p['parent_state'] != 'ema'
            or (p['training_images'], p['validation_images']) != (1400, 600)
            or (p['batch_size'], p['accumulate']) not in ((2, 8), (4, 4))
            or p['workers'] not in (0, 2, 4) or p['save_epochs'] != [10, 20]):
        raise ValueError('Unexpected R17 paired-tail contract')
    return p


def base(p):
    return read(ROOT / p['base_recipe'])


def effective(p, source, dataset, output, cpu=False):
    """Pure configuration transformation; no in-place mutation or model construction."""
    d = deepcopy(source)
    d.pop('__include__', None)
    d.pop('lr_scheduler', None)
    d.pop('lr_warmup_scheduler', None)
    d.update(num_classes=12, remap_mscoco_category=False, device='cpu' if cpu else 'cuda',
             use_amp=not cpu, use_ema=True, sync_bn=False, seed=p['seed'],
             output_dir=str(output), epoches=p['epochs'], eval_spatial_size=[p['imgsz']]*2,
             warmup_iter=p['warmup_epochs']*(p['training_images']//p['batch_size']),
             flat_epoch=p['warmup_epochs'], no_aug_epoch=0, lr_gamma=p['lr_min_factor'])
    d['DINOv3STAs'].update(weights_path=None, finetune=True)
    d['HGNetv2']['pretrained'] = False
    d['optimizer']['lr'] = p['lr']
    for group in d['optimizer']['params']:
        if 'lr' in group:
            group['lr'] = p['lr_backbone']
    d['ema'].update(decay=p['ema_decay'], warmups=p['ema_warmups'], start=0)
    d['DEIMCriterion']['matcher']['matcher_change_epoch'] = 0
    for key, split in (('train_dataloader', 'train'), ('val_dataloader', 'val')):
        loader = d[key]
        loader.pop('batch_size', None)
        loader.update(total_batch_size=p['batch_size'] if split=='train' else 1,
                      num_workers=0 if cpu else p['workers'], persistent_workers=False)
        loader['dataset'].update(img_folder=str(Path(dataset['dataset'])/'visible'),
                                 ann_file=str(ROOT/base(p)['data_root']/(split+'.json')))
        transforms = loader['dataset']['transforms']
        for op in transforms['ops']:
            if op['type'] == 'Resize':
                op['size'] = [p['imgsz']]*2
        if split == 'train':
            excluded = {'Mosaic','RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop'}
            transforms['ops'] = [op for op in transforms['ops'] if op['type'] not in excluded]
            transforms['policy'] = None
            transforms['mosaic_prob'] = 0
    d['train_dataloader']['collate_fn'].update(base_size=p['imgsz'], base_size_repeat=None,
        mixup_prob=0, mixup_epochs=[0,0], copyblend_prob=0, copyblend_epochs=[0,0],
        stop_epoch=0, data_vis=False, vis_save=str(Path(output)/'unused-augmentation-vis'))
    return d


def setup(p, output, cpu=False):
    import r15_deimv2 as legacy
    from r11_deim import prepared
    b = base(p)
    legacy.runtime(b)
    from engine.core import YAMLConfig
    from engine.core.yaml_utils import load_config
    source = load_config(str(ROOT/b['source_root']/b['upstream_config']), {})
    dataset = prepared(ROOT/b['data_root'])
    d = effective(p, source, dataset, output, cpu)
    config_path = Path(output)/('cpu_config.yml' if cpu else 'effective_config.yml')
    if config_path.exists() and read(config_path) != d:
        raise ValueError('Existing effective config differs')
    write(config_path, d)
    return YAMLConfig(str(config_path)), dataset


def upstream_ready(p):
    """No checkpoint reads until the complete upstream job is sealed successfully."""
    job = ROOT/'runs/val/mmd-r15-jobs'/('job-'+p['upstream_job'])
    if not (job/'exit_code.txt').exists() or int((job/'exit_code.txt').read_text()) != 0:
        raise RuntimeError('Upstream queue has not successfully exited')
    if read(job/'status.json')['state'] != 'completed':
        raise RuntimeError('Upstream queue is not completed')
    task = job/p['upstream_task']
    if int((task/'exit_code.txt').read_text()) != 0 or read(task/'status.json')['state'] != 'completed':
        raise RuntimeError('Upstream task is not completed')
    index = read(task/'artifact_index.json')['files']
    for relative in ('final/report.json','final/native-score.json','final-score/report.json','final/acceptance.json',
                     'best/report.json','best/native-score.json','best-score/report.json','best/acceptance.json'):
        if relative not in index or digest(task/relative) != index[relative]['sha256']:
            raise RuntimeError('Upstream sealed score evidence differs: '+relative)
    report = read(task/'final/report.json')
    if report['checkpoint_epoch'] != 100 or report['checkpoint_selection_bias'] or report['h600_training_overlap']:
        raise RuntimeError('Parent is not non-overlap fixed final100')
    if digest(ROOT/p['parent']) != report['checkpoint_sha256']:
        raise RuntimeError('Parent checkpoint differs from sealed export')
    return {'parent_sha256':report['checkpoint_sha256'], 'artifact_index_sha256':digest(task/'artifact_index.json')}


def transfer_parent(model, checkpoint):
    """Load only parent EMA; regenerate resolution-dependent anchors, reset optimizer/EMA history."""
    import torch
    from r15_deimv2 import verify_qkv_masks
    from r11_deim_runtime import assert_fp32
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck['last_epoch'] != 99 or ck['r15_identity']['recipe']['training_images'] != 1400:
        raise ValueError('Parent epoch/data scope differs')
    state = dict(ck['ema']['module'])
    derived = {'decoder.anchors','decoder.valid_mask'}
    for key in derived:
        state.pop(key)
    result = model.load_state_dict(state, strict=False)
    if set(result.missing_keys) != derived or result.unexpected_keys:
        raise ValueError('Parent transfer has unapproved omissions')
    assert_fp32(model.state_dict())
    verify_qkv_masks(model.state_dict(), state)
    return {'parent_epoch':100, 'parent_state':'ema', 'derived_buffers':sorted(derived),
            'optimizer':'new AdamW', 'ema_history':'reset from transferred parent EMA',
            'loaded_tensors':len(state)}


def identity(p, parent_record):
    deps = ['r17_astra_deim.py','r15_deimv2.py','r11_deim.py','r11_deim_runtime.py',
            'r12_deim_transforms.py',p['base_recipe']]
    return {'protocol':'mmd-r17-astra-deim-tail-v1','recipe':p, 'parent':parent_record,
            'source_sha256':{n:digest(ROOT/n) for n in deps},
            'data_manifest_sha256':digest(ROOT/base(p)['data_root']/'manifest.json')}


def require_approval(p, path, operation):
    if path is None or not Path(path).is_file():
        raise PermissionError('User approval file is required before '+operation)
    a = read(path)
    fingerprint = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    if (a.get('approved') is not True or not a.get('approved_by_user')
            or a.get('recipe_sha256') != fingerprint or operation not in a.get('operations', [])
            or a.get('runtime_sha256') != digest(__file__)):
        raise PermissionError('Missing matching user approval for '+operation)


def cpu_check(p, output):
    """Real source, COCO loader, pretrained numerical transfer; no forward/backward."""
    from r17_astra_cpu import constrain, memory_snapshot
    before = constrain()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    cfg, dataset = setup(p, output, cpu=True)
    import r15_deimv2 as legacy
    model = cfg.model
    transfer = legacy.transfer(model, ROOT/base(p)['initialization']['path'])
    names = {id(v):k for k,v in model.named_parameters()}
    optimizer = cfg.optimizer
    for group in optimizer.param_groups:
        group.setdefault('initial_lr', group['lr'])
    groups = [{'lr':g['lr'],'weight_decay':g['weight_decay'],
               'parameters':sum(x.numel() for x in g['params']),
               'sample_names':[names[id(x)] for x in g['params']][:4]} for g in optimizer.param_groups]
    seen = [id(x) for g in optimizer.param_groups for x in g['params']]
    assert len(seen) == len(set(seen)) == sum(x.requires_grad for x in model.parameters())
    # Real pinned scheduler, exact boundary values and resume recipe rejection;
    # the scalar optimizer is CPU-only and does not execute a detector forward.
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from r11_deim_runtime import tracked_schedule
    scalar = torch.nn.Parameter(torch.tensor(1.0))
    small_optimizer = torch.optim.AdamW([{'params':[scalar], 'initial_lr':p['lr']}], lr=p['lr'])
    spec = dict(lr_gamma=p['lr_min_factor'],iter_per_epoch=700,total_epochs=20,warmup_iter=700,flat_epochs=1,no_aug_epochs=0)
    scheduler = tracked_schedule(FlatCosineLRScheduler)(small_optimizer,**spec)
    schedule_samples = {}
    for step in (0,700,7000,13999):
        scheduler.step(step,small_optimizer)
        schedule_samples[str(step)] = small_optimizer.param_groups[0]['lr']
    assert schedule_samples['0']==0 and schedule_samples['700']==p['lr']
    scalar.grad = torch.ones_like(scalar)
    small_optimizer.step()
    saved_optimizer = deepcopy(small_optimizer.state_dict())
    saved_schedule = scheduler.state_dict()
    twin = torch.nn.Parameter(torch.tensor(1.0))
    resumed_optimizer = torch.optim.AdamW([{'params':[twin], 'initial_lr':p['lr']}],lr=p['lr'])
    resumed_schedule = tracked_schedule(FlatCosineLRScheduler)(resumed_optimizer,**spec)
    resumed_optimizer.load_state_dict(saved_optimizer)
    resumed_schedule.load_state_dict(saved_schedule)
    assert resumed_schedule.state_dict()==saved_schedule
    assert all(torch.equal(resumed_optimizer.state_dict()['state'][0][k], saved_optimizer['state'][0][k]) for k in ('step','exp_avg','exp_avg_sq'))
    bad = {**saved_schedule,'spec':{**saved_schedule['spec'],'total_epochs':21}}
    try:
        resumed_schedule.load_state_dict(bad)
    except ValueError:
        rejected = True
    else:
        raise AssertionError('Changed resume schedule was accepted')
    model_bytes = sum(x.numel()*x.element_size() for x in model.state_dict().values())
    del optimizer, model
    # Lazy YAMLConfig still owns model; no extra clone, EMA or full optimizer state created.
    batches = []
    for split in ('train','val'):
        loader = cfg.train_dataloader if split=='train' else cfg.val_dataloader
        loader.set_epoch(0)
        images, targets = next(iter(loader))
        assert images.shape[1:] == (3,p['imgsz'],p['imgsz']) and torch.isfinite(images).all()
        assert all(t['labels'].min() >= 0 and t['labels'].max() < 12 for t in targets if len(t['labels']))
        assert all('mixup' not in t for t in targets)
        batches.append({'split':split,'images':len(loader.dataset),'input_shape':list(images.shape),
                        'targets':[len(t['labels']) for t in targets],
                        'orig_size':[t['orig_size'].tolist() for t in targets], 'workers':loader.num_workers})
        memory_snapshot(minimum_free_gib=3)
    assert not torch.cuda.is_initialized()
    result = {'passed':True,'cuda_smoke':'not_run','model_forward':'not_run',
              'formal_parent_transfer':'pending upstream completion; public COCO initialization used only for CPU shape/numerical checks',
              'transfer':transfer,'model_state_bytes':model_bytes,'optimizer_groups':groups,'batches':batches,
              'cpu_scalar_lifecycle':{'schedule_samples':schedule_samples,'optimizer_moments_restored':True,'changed_schedule_rejected':rejected},
              'recipe':p,'seconds':time.perf_counter()-started,'before':before,'after':memory_snapshot(),
              'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),
              'cuda_initialized':torch.cuda.is_initialized(), 'source_sha256':digest(__file__)}
    write(output/'cpu_admission.json',result)
    return result


def fit(p, output, approval, resume=False, interrupt_after=0, smoke=None):
    require_approval(p, approval, 'cuda_smoke' if interrupt_after else 'train')
    parent_record = upstream_ready(p)
    ident = identity(p, parent_record)
    if not interrupt_after:
        admission = read(smoke)
        if not admission.get('passed') or admission.get('identity') != ident:
            raise RuntimeError('Matching CUDA smoke admission required')
    import torch
    from r15_deimv2 import save_checkpoint
    from r11_deim_runtime import cpu_state, assert_fp32, capture_rng, restore_rng, tracked_schedule, epoch_function
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    cfg, dataset = setup(p, output)
    from engine.solver._solver import BaseSolver
    from engine.solver import det_engine
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.misc import dist_utils
    from r12_deim_transforms import configure_workers
    dist_utils.setup_seed(p['seed'])
    cfg.tuning = str(ROOT/p['parent'])
    cfg.resume = None
    class Solver(BaseSolver):
        def load_tuning_state(self, path):
            self.transfer_record = transfer_parent(self.model, path)
    solver = Solver(cfg)
    solver.train()
    configure_workers(cfg)
    for group in solver.optimizer.param_groups:
        group.setdefault('initial_lr',group['lr'])
    n = len(solver.train_dataloader)
    assert n == 1400//p['batch_size'] and len(solver.val_dataloader.dataset) == 600
    solver.lr_scheduler = tracked_schedule(FlatCosineLRScheduler)(solver.optimizer,
        lr_gamma=p['lr_min_factor'], iter_per_epoch=n, total_epochs=p['epochs'],
        warmup_iter=p['warmup_epochs']*n, flat_epochs=p['warmup_epochs'], no_aug_epochs=0)
    if resume:
        ck = torch.load(output/'last.pth', map_location='cpu', weights_only=False)
        if ck['r17_identity'] != ident:
            raise ValueError('Resume identity differs')
        solver.load_state_dict(ck)
        restore_rng(ck['rng'])
        assert solver.lr_scheduler.last_iter == (solver.last_epoch+1)*n-1
        assert [g['lr'] for g in solver.optimizer.param_groups] == [g['lr'] for g in ck['optimizer']['param_groups']]
        assert solver.ema.updates == ck['ema']['updates'] and solver.scaler.state_dict() == ck['scaler']
        saved_epoch = ck['last_epoch']+1
        write(output/'resume_verification.json',{'identity':ident,'restored_epoch':saved_epoch,
            'scheduler_last_iter':solver.lr_scheduler.last_iter,'ema_updates':solver.ema.updates,
            'lr_and_scaler_equal':True,'checkpoint_sha256':digest(output/'last.pth')})
        del ck
        if interrupt_after and saved_epoch >= interrupt_after:
            raise SystemExit(75)
    else:
        solver.lr_scheduler.step(0,solver.optimizer)
    write(output/'provenance.json', {'identity':ident,'transfer':solver.transfer_record})
    epoch_fn, _ = epoch_function(det_engine)
    prior_steps=max((float(v['step']) for v in solver.optimizer.state.values()),default=0)
    for epoch in range(solver.last_epoch+1,p['epochs']):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        solver.train_dataloader.set_epoch(epoch)
        metrics = epoch_fn(True,solver.lr_scheduler,solver.model,solver.criterion,
            solver.train_dataloader,solver.optimizer,solver.device,epoch,max_norm=cfg.clip_max_norm,
            print_freq=100,ema=solver.ema,scaler=solver.scaler,accumulate=p['accumulate'])
        if not all(math.isfinite(float(v)) for v in metrics.values()):
            raise ValueError('Nonfinite training metrics')
        native,_ = det_engine.evaluate(solver.ema.module,solver.criterion,solver.postprocessor,
            solver.val_dataloader,solver.evaluator,solver.device)
        solver.last_epoch = epoch
        state = cpu_state(solver.state_dict())
        for key in ('model','ema','optimizer'):
            assert_fp32(state[key],key)
        telemetry = {'epoch':epoch+1,'seconds':time.perf_counter()-started,'train':metrics,'native':native,
                     'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
                     'free_mib':torch.cuda.mem_get_info()[0]/2**20,
                     'optimizer_steps':max(float(v['step']) for v in state['optimizer']['state'].values())}
        if not math.isfinite(native['coco_eval_bbox'][0]) or telemetry['optimizer_steps'] <= prior_steps:
            raise ValueError('Nonfinite native metric or no optimizer progress')
        prior_steps=telemetry['optimizer_steps']
        state.update(r17_identity=ident,rng=capture_rng(),r17_telemetry=telemetry)
        if epoch+1 in p['save_epochs']:
            save_checkpoint(output/f'epoch{epoch+1:03}.pth',state)
        save_checkpoint(output/'last.pth',state)
        del state
        with (output/'epochs.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(telemetry,allow_nan=False)+'\n')
        if interrupt_after and epoch+1 >= interrupt_after:
            if telemetry['free_mib'] < 512:
                raise RuntimeError('CUDA smoke has less than512MiB free memory')
            raise SystemExit(75)
    write(output/'complete.json',{'identity':ident,'epoch':p['epochs'],'checkpoint_sha256':digest(output/'last.pth')})


def collect(p, run, output, approval, preview=False):
    require_approval(p,approval,'cuda_smoke' if preview else 'train')
    parent_record=upstream_ready(p)
    import torch
    from r15_deimv2 import save_checkpoint, verify_qkv_masks
    from r11_deim_runtime import cpu_state
    from r7_rtdetr import candidate_box
    from r4b_collect_candidates import save_candidates
    from e05_competition_eval import CLASSES
    checkpoint=run/'last.pth'
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck['r17_identity']!=identity(p,parent_record) or ck['last_epoch']+1!=(2 if preview else 20):
        raise ValueError('Export identity/epoch differs')
    cfg,data=setup(p,run)
    model=cfg.model
    model.load_state_dict(ck['ema']['module'],strict=True)
    verify_qkv_masks(model.state_dict(),ck['ema']['module'])
    model=model.cuda().eval()
    from r12_deim_transforms import configure_workers
    configure_workers(cfg)
    stems=data['stems']['val'][::25] if preview else data['stems']['val']
    wanted=set(stems)
    annotations=read(ROOT/base(p)['data_root']/'val.json')
    images={row['id']:row for row in annotations['images']}
    output.mkdir(parents=True,exist_ok=False)
    values,posts,dimensions,records={},{},{},[]
    with torch.inference_mode():
        for samples,targets in cfg.val_dataloader:
            image_id=int(targets[0]['image_id'].item())
            image=images[image_id]; stem=Path(image['file_name']).stem
            if stem not in wanted:
                continue
            w,h=image['width'],image['height']
            sizes=torch.stack([t['orig_size'] for t in targets])
            assert sizes.tolist()==[[w,h]]
            raw=model(samples.cuda())
            assert raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4)
            post=cpu_state(cfg.postprocessor(raw,sizes.cuda())[0])
            if not all(torch.isfinite(x).all() for x in post.values()):
                raise ValueError('Nonfinite export')
            posts[image_id]=post; rows=[]
            for box,label,score in zip(post['boxes'].tolist(),post['labels'].tolist(),post['scores'].tolist()):
                row=candidate_box(label,(box[0]/w,box[1]/h,box[2]/w,box[3]/h),score)
                if row is not None:
                    rows.append(row)
            values[stem]=rows; dimensions[stem]=[w,h]; records.append({'stem':stem,'image_id':image_id})
    assert set(values)==wanted
    save_candidates(output/'candidates.json.gz',{s:values[s] for s in stems})
    save_checkpoint(output/'native-post.pth',posts)
    write(output/'report.json',{'protocol':'mmd-r17-astra-candidates-v1','candidate_family':'deim',
        'images':len(stems),'image_stems':stems,'classes':list(CLASSES),'preview':preview,
        'training_images':1400,'h600_training_overlap':False,'checkpoint_selection_bias':False,
        'checkpoint_epoch':ck['last_epoch']+1,'checkpoint_path':str(checkpoint.resolve()),
        'checkpoint_sha256':digest(checkpoint),'candidate_sha256':digest(output/'candidates.json.gz'),
        'native_post_sha256':digest(output/'native-post.pth'),'identity':ck['r17_identity'],
        'dimensions':dimensions,'records':records,'native_coco_at_checkpoint':ck['r17_telemetry']['native'],
        'native_score_artifact':'native-score.json',
        'inference':{'precision':'FP32','resize':'square'+str(p['imgsz']),'normalization':'ImageNet RGB',
                     'postprocess':'native flattened query-class top300; clipped; no NMS'}})


def native_score(p, output):
    import r15_deimv2 as legacy
    legacy.runtime(base(p))
    import torch
    from faster_coco_eval import COCO
    from engine.data import CocoEvaluator
    from r11_candidate_eval import _read_rows
    report=read(output/'report.json')
    if digest(output/'candidates.json.gz')!=report['candidate_sha256'] or digest(output/'native-post.pth')!=report['native_post_sha256']:
        raise ValueError('Candidate/native hash mismatch')
    posts=torch.load(output/'native-post.pth',map_location='cpu',weights_only=False)
    bank=_read_rows(output/'candidates.json.gz')
    converted={}
    for row in report['records']:
        stem=row['stem']; w,h=report['dimensions'][stem]
        converted[row['image_id']]={'boxes':torch.tensor([[b.xyxy[0]*w,b.xyxy[1]*h,b.xyxy[2]*w,b.xyxy[3]*h] for b in bank[stem]],dtype=torch.float32).reshape(-1,4),
                                   'labels':torch.tensor([b.category for b in bank[stem]],dtype=torch.int64),
                                   'scores':torch.tensor([b.confidence for b in bank[stem]],dtype=torch.float32)}
    coco=COCO(str(ROOT/base(p)['data_root']/'val.json'))
    result={'preview':report['preview'],'passed':False}
    for key,predictions in (('full_post',posts),('converted',converted)):
        evaluator=CocoEvaluator(coco,['bbox']); evaluator.update(predictions)
        evaluator.synchronize_between_processes(); evaluator.accumulate(); evaluator.summarize()
        result[key]={'coco_eval_bbox':evaluator.coco_eval['bbox'].stats.tolist()}
    if not report['preview']:
        delta=result['full_post']['coco_eval_bbox'][0]-report['native_coco_at_checkpoint']['coco_eval_bbox'][0]
        result['checkpoint_ap_delta']=delta
        if abs(delta)>1e-6:
            write(output/'native-score.json',result)
            raise ValueError('Export does not reproduce native checkpoint AP')
    result['passed']=True
    write(output/'native-score.json',result)


def admit(p, run, preview_dir):
    """Only actual completed GPU lifecycle/export evidence can create admission."""
    report=read(preview_dir/'report.json'); native=read(preview_dir/'native-score.json')
    scores=read(preview_dir.parent/(preview_dir.name+'-score')/'report.json')
    rows=[json.loads(x) for x in (run/'epochs.jsonl').read_text().splitlines()]
    expected=identity(p,upstream_ready(p))
    resumed=read(run/'resume_verification.json')
    if ([r['epoch'] for r in rows]!=[1,2] or report['checkpoint_epoch']!=2
            or not report['preview'] or not native['passed'] or report['identity']!=expected
            or resumed['identity']!=expected or resumed['restored_epoch']!=1
            or rows[1]['optimizer_steps']<=rows[0]['optimizer_steps']
            or scores['candidate_sha256']!=report['candidate_sha256']
            or scores['checkpoint_sha256']!=report['checkpoint_sha256']):
        raise ValueError('CUDA lifecycle/export/score evidence incomplete')
    write(run/'cuda_admission.json',{'passed':True,'identity':expected,
        'epoch1_save_epoch2_resume':'completed','preview_images':report['images'],
        'evidence':{str(path):digest(path) for path in (preview_dir/'report.json',preview_dir/'native-score.json',preview_dir.parent/(preview_dir.name+'-score')/'report.json')},
        'limitations':'Bounded complete low-augmentation epochs, not a worst-case memory guarantee'})


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('cpu_check','fit','collect','native_score','admit','check'))
    parser.add_argument('--config',type=Path,default=ROOT/'mmd_r17_astra_deim_tail.json')
    parser.add_argument('--resolution',type=int,choices=(1024,1280))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--approval',type=Path)
    parser.add_argument('--smoke',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--operation',choices=('cuda_smoke','train'),default='cuda_smoke')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--interrupt-after-epoch',type=int,default=0)
    a=parser.parse_args()
    p=plan(a.config,a.resolution)
    if a.mode=='check':
        require_approval(p,a.approval,a.operation)
        result={'identity':identity(p,upstream_ready(p)),'operation':a.operation,'ready_for_launch_checks':True}
        write(a.output,result)
        print(json.dumps(result))
    elif a.mode=='cpu_check':
        result=cpu_check(p,a.output)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    elif a.mode=='fit':
        fit(p,a.output,a.approval,a.resume,a.interrupt_after_epoch,a.smoke)
    elif a.mode=='collect':
        collect(p,a.run,a.output,a.approval,a.preview)
    elif a.mode=='native_score':
        from r17_astra_cpu import constrain
        constrain()
        import torch
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        native_score(p,a.output)
    else:
        admit(p,a.run,a.output)


if __name__=='__main__':
    cli()
