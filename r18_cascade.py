"""R18 official MMDetection Cascade lifecycle, with an explicit Windows ops bridge.

No CUDA is initialized on import. GPU commands require a hash-bound approval and
the launcher's GPU lease. CPU diagnostics use a separately declared small probe.
"""
import argparse
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / 'mmd_r18_cascade.json'
SOURCE = ROOT / 'external/mmdetection-r18'
DATA = ROOT / 'runs/data/mmd-r11-coco'
REGISTRY = ROOT / 'runs/ops/r18-preparation/setup/registry.json'


class CascadeAdmissionError(ValueError):
    """A measured Cascade numerical/operator/admission failure, not control failure."""


def failure_record(error, stage, mode):
    # Unknown RuntimeError/ValueError, IO, authorization and identity failures
    # remain fail-fast. Never infer fallback from message substrings or exit 1.
    torch = sys.modules.get('torch')
    oom = torch is not None and isinstance(error, torch.cuda.OutOfMemoryError)
    eligible = isinstance(error, (CascadeAdmissionError, ImportError, NotImplementedError)) or oom
    return {'schema':'mmd-r18-cascade-failure-v1','stage':stage,'mode':mode,'exit_code':1,
        'fallback_eligible':bool(eligible),'exception_type':type(error).__name__,
        'reason':str(error),'runtime_sha256':sha(__file__)}


def sample_cuda_memory(observation):
    import torch
    free, _ = torch.cuda.mem_get_info()
    observation['samples'] += 1
    observation['minimum_free_mib'] = min(observation['minimum_free_mib'], free/2**20)
    observation['peak_reserved_mib'] = torch.cuda.max_memory_reserved()/2**20
    observation['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20


def start_cuda_memory(phase):
    import torch
    torch.cuda.reset_peak_memory_stats()
    observation = {'phase':phase,'device':'cuda','samples':0,'minimum_free_mib':float('inf'),
        'device_total_mib':torch.cuda.get_device_properties(0).total_memory/2**20}
    sample_cuda_memory(observation)
    return observation


def smoke_memory(history, validation, preview):
    """Pure CPU admission contract for the four existing CUDA workload phases."""
    observations = {f'train_epoch{r["epoch"]}':r['cuda_memory']['training'] for r in history}
    observations.update(validation=validation['cuda_memory'], preview=preview['cuda_memory'])
    if history[1]['cuda_memory']['validation'] != observations['validation']:
        raise ValueError('Validation memory evidence differs from epoch record')
    expected = {'train_epoch1':('training',1400),'train_epoch2':('training',1400),
                'validation':('validation',600),'preview':('export',24)}
    if set(observations) != set(expected):raise ValueError('Incomplete Smoke memory phases')
    for name, r in observations.items():
        phase, images = expected[name]
        if (r['device']!='cuda' or r['phase']!=phase or r['images']!=images
            or type(r['samples']) is not int or r['samples']<2):
            raise ValueError('Incomplete CUDA memory observation: '+name)
        keys = ('minimum_free_mib','device_total_mib','peak_reserved_mib','peak_allocated_mib')
        if any(type(r[k]) not in (int,float) or not math.isfinite(r[k]) or r[k]<0 for k in keys):
            raise ValueError('Invalid CUDA memory observation: '+name)
        total = r['device_total_mib']
        if not (0<total and r['minimum_free_mib']<=total
                and r['peak_allocated_mib']<=r['peak_reserved_mib']<=total):
            raise ValueError('Inconsistent CUDA memory observation: '+name)
        if total-r['peak_reserved_mib']<768 or r['minimum_free_mib']<768:
            raise CascadeAdmissionError('Insufficient measured CUDA headroom: '+name)
    return {'observations':observations,
        'minimum_free_mib':min(r['minimum_free_mib'] for r in observations.values()),
        'minimum_allocator_headroom_mib':min(r['device_total_mib']-r['peak_reserved_mib'] for r in observations.values())}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def recipe():
    cfg = read(RECIPE)
    if (cfg['schema'] != 'mmd-r18-cascade-v1' or cfg['training_images'] != 1400
        or cfg['epochs']!=48 or cfg['milestone_epochs']!=[32,44]
        or cfg['checkpoint_epochs']!=[12,24,36,48]):
        raise ValueError('Unexpected R18 recipe')
    return cfg


@lru_cache(maxsize=1)
def identity():
    registry = read(REGISTRY)
    if registry['commit'] != recipe()['commit'] or sha(registry['weight_path']) != registry['weight_sha256']:
        raise ValueError('Source/COCO weight identity differs')
    return {'recipe_sha256': sha(RECIPE), 'runtime_sha256': {p: sha(ROOT/p) for p in
            ('r18_cascade.py','r18_ops.py')}, 'source_commit': registry['commit'],
            'pretrained_sha256': registry['weight_sha256'], 'data_manifest_sha256': sha(DATA/'manifest.json')}


def runtime():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(SOURCE))
    from r18_ops import install
    install()
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    from r18_ops import register_roi_extractor
    register_roi_extractor()
    import mmdet
    import mmcv
    import mmengine
    if (mmdet.__version__,mmcv.__version__,mmengine.__version__) != ('3.3.0','2.1.0','0.10.7'):
        raise ValueError('Pinned detection runtime versions differ')
    if Path(mmdet.__file__).resolve() != (SOURCE/'mmdet/__init__.py').resolve():
        raise ValueError('Unexpected mmdet import')
    return torch


def build_model(device, cpu_probe=False):
    from mmengine.config import Config
    from mmdet.registry import MODELS
    cfg = Config.fromfile(str(SOURCE / recipe()['official_config']))
    cfg.model.backbone.init_cfg = None
    cfg.model.backbone.with_cp = True
    for head in cfg.model.roi_head.bbox_head:
        head.num_classes = 12
    cfg.model.roi_head.bbox_roi_extractor.roi_layer.use_torchvision = True
    cfg.model.roi_head.bbox_roi_extractor.roi_layer.aligned = True
    cfg.model.roi_head.bbox_roi_extractor.type = 'R18FP32RoIExtractor'
    if cpu_probe:
        cfg.model.train_cfg.rpn.sampler.num = 32
        cfg.model.train_cfg.rpn_proposal.nms_pre = 64
        cfg.model.train_cfg.rpn_proposal.max_per_img = 64
        for stage in cfg.model.train_cfg.rcnn: stage.sampler.num = 32
        cfg.model.test_cfg.rpn.nms_pre = 64
        cfg.model.test_cfg.rpn.max_per_img = 64
    model = MODELS.build(cfg.model)
    model.init_weights()
    return model.to(device), cfg.model.to_dict()


def transfer(model):
    import torch
    state = torch.load(read(REGISTRY)['weight_path'], map_location='cpu', weights_only=False)['state_dict']
    current = model.state_dict()
    heads = {f'roi_head.bbox_head.{i}.fc_cls.{part}' for i in range(3) for part in ('weight','bias')}
    matched, skipped = {}, []
    for key, target in current.items():
        if key in heads:
            if state[key].shape[0] != 81 or target.shape[0] != 13:
                raise ValueError('Classification head transfer contract differs')
            skipped.append(key)
        elif key.endswith('num_batches_tracked') and key not in state:
            # PyTorch silently supplies this legacy BN buffer during loading.
            matched[key] = target
        elif key not in state or state[key].shape != target.shape:
            raise ValueError('Unexpected COCO transfer mismatch: ' + key)
        else:
            matched[key] = state[key]
    result = model.load_state_dict(matched, strict=False)
    if set(result.missing_keys) != set(skipped) or result.unexpected_keys:
        raise ValueError('Unexpected transfer omissions')
    return {'matched': len(matched), 'reinitialized': skipped, 'source_only': sorted(set(state)-set(current))}


def dataset(train, cpu_probe=False):
    from mmdet.datasets import CocoDataset
    from r11_deim import prepared
    from e05_competition_eval import CLASSES
    data = prepared(DATA)
    cfg = recipe()
    size = (448,256) if cpu_probe else (cfg['max_long_edge'],cfg['short_edge'])
    pipeline = [dict(type='LoadImageFromFile'),dict(type='LoadAnnotations',with_bbox=True),
                dict(type='Resize',scale=size,keep_ratio=True)]
    if train: pipeline.append(dict(type='RandomFlip',prob=.5))
    pipeline.append(dict(type='PackDetInputs'))
    ds = CocoDataset(ann_file=str(DATA / ('train.json' if train else 'val.json')),
        data_prefix={'img': str(Path(data['dataset'])/'visible')},
        metainfo={'classes': tuple(CLASSES)}, pipeline=pipeline,
        test_mode=not train, filter_cfg=None, serialize_data=False)
    if len(ds) != (1400 if train else 600) or ds.cat_ids != list(range(12)):
        raise ValueError('Frozen dataset/category map differs')
    return ds


def loader(ds, train, batch=1):
    import torch
    from mmengine.dataset import pseudo_collate
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=train,
        num_workers=0, collate_fn=pseudo_collate, drop_last=False)


def optimizer(model):
    import torch
    cfg = recipe()['optimizer']
    return torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
        lr=cfg['lr'], momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])


def scheduler(opt):
    import torch
    cfg = recipe(); per_epoch = math.ceil(1400/8)
    def factor(update):
        warm = min(1., (update+1)/cfg['warmup_updates'])
        return warm * cfg['gamma'] ** sum(update >= e*per_epoch for e in cfg['milestone_epochs'])
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def training_schedule():
    cfg=recipe();per_epoch=math.ceil(cfg['training_images']/8)
    return {'epochs':cfg['epochs'],'updates_per_epoch':per_epoch,'total_updates':cfg['epochs']*per_epoch,
        'warmup_updates':cfg['warmup_updates'],'milestone_updates':[e*per_epoch for e in cfg['milestone_epochs']],
        'checkpoint_epochs':cfg['checkpoint_epochs'],'smoke_executes_epochs':[1,2],
        'smoke_uses_full_schedule':True}


def validate_export_endpoint(checkpoint, name, preview=False):
    target=2 if preview else recipe()['epochs']
    epoch=checkpoint['epoch']
    if name=='best' and not preview:
        valid=2<=epoch<=target and epoch%recipe()['validation_interval']==0
    else:
        valid=epoch==target
    if not valid or checkpoint['updates']!=epoch*training_schedule()['updates_per_epoch']:
        raise ValueError('Export endpoint is not matched Smoke2, Final48 or eligible Best')


def save_checkpoint(path, model, opt, scaler, sched, epoch, updates, best):
    import torch
    import numpy as np
    value = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(),
             'scheduler': sched.state_dict(), 'epoch': epoch, 'updates': updates, 'best': best,
             'identity': identity(), 'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
             'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if next(model.parameters()).device.type == 'cuda' else []}}
    tmp = Path(str(path)+'.tmp'); torch.save(value,tmp); tmp.replace(path)


def restore(path, model, opt=None, scaler=None, sched=None):
    import torch
    import numpy as np
    ck = torch.load(path,map_location='cpu',weights_only=False)
    if ck['identity'] != identity(): raise ValueError('Checkpoint identity changed')
    model.load_state_dict(ck['model'],strict=True)
    if opt is not None:
        opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);sched.load_state_dict(ck['scheduler'])
        random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy']);torch.set_rng_state(ck['rng']['torch'])
        if ck['rng']['cuda']: torch.cuda.set_rng_state_all(ck['rng']['cuda'])
    return ck


def raw_predict(model, packed):
    data = model.data_preprocessor(packed, False)
    feats = model.extract_feat(data['inputs'])
    samples = data['data_samples']
    proposals = model.rpn_head.predict(feats, samples, rescale=False)
    raw = model.roi_head.predict_bbox(feats,[s.metainfo for s in samples],proposals,None,rescale=True)
    return raw, samples, [list(f.shape) for f in feats], data


def rows(inst, shape):
    h,w = shape[:2]
    result = []
    for box,score,label in zip(inst.bboxes.detach().float().cpu().tolist(),
                               inst.scores.detach().float().cpu().tolist(),inst.labels.cpu().tolist()):
        x1,y1,x2,y2 = box
        x1,x2 = max(0.,min(w,x1)),max(0.,min(w,x2))
        y1,y2 = max(0.,min(h,y1)),max(0.,min(h,y2))
        if x2>x1 and y2>y1:
            result.append([label,(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h,score])
    return result


def export(model, output, checkpoint, limit=None, cpu_probe=False, parity=True, memory_phase='export'):
    import torch
    from mmengine.structures import InstanceData
    from mmdet.models.layers import multiclass_nms
    from e05_competition_eval import CLASSES
    output = Path(output)
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    ds = dataset(False,cpu_probe); dl = loader(ds,False)
    banks = {k:{} for k in ('native-final','candidates','fusion-candidates')}
    coco, geometry = [], []
    model.eval()
    memory = start_cuda_memory(memory_phase) if next(model.parameters()).device.type=='cuda' else None
    with torch.no_grad():
        for index,packed in enumerate(dl):
            if limit is not None and index >= limit: break
            raw,samples,fpn,data = raw_predict(model,packed)
            s=samples[0]; r=raw[0]; stem=Path(s.img_path).stem
            if r.bboxes.shape[1] != 4 or r.scores.shape[1] != 13:
                raise ValueError('Expected class-agnostic Cascade boxes and 12+background probabilities')
            if not torch.isfinite(r.bboxes).all() or not torch.isfinite(r.scores).all():
                raise CascadeAdmissionError('Nonfinite inference')
            native_boxes,native_labels = multiclass_nms(r.bboxes,r.scores,.05,dict(type='nms',iou_threshold=.5),100)
            fusion_boxes,fusion_labels = multiclass_nms(r.bboxes,r.scores,.001,dict(type='nms',iou_threshold=.5),1000)
            native=InstanceData(bboxes=native_boxes[:,:4],scores=native_boxes[:,4],labels=native_labels)
            fusion=InstanceData(bboxes=fusion_boxes[:,:4],scores=fusion_boxes[:,4],labels=fusion_labels)
            ri,ci=(r.scores[:,:12]>.001).nonzero(as_tuple=True)
            expanded=InstanceData(bboxes=r.bboxes[ri],scores=r.scores[ri,ci],labels=ci)
            banks['native-final'][stem]=rows(native,s.ori_shape)
            banks['candidates'][stem]=rows(expanded,s.ori_shape)
            banks['fusion-candidates'][stem]=rows(fusion,s.ori_shape)
            if parity and index==0:
                official=model.predict(data['inputs'],data['data_samples'],rescale=True)[0].pred_instances
                torch.testing.assert_close(native.bboxes,official.bboxes)
                torch.testing.assert_close(native.scores,official.scores)
                torch.testing.assert_close(native.labels,official.labels)
            h,w=s.ori_shape
            for cls,x,y,bw,bh,score in banks['native-final'][stem]:
                coco.append(dict(image_id=s.img_id,category_id=cls,bbox=[(x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h],score=score))
            if index<2: geometry.append({'stem':stem,'original':list(s.ori_shape),'content':list(s.img_shape),
                'batch_padding':list(data['inputs'].shape),'scale_factor':list(s.scale_factor),'fpn':fpn})
            if memory is not None:sample_cuda_memory(memory)
    for key,bank in banks.items():
        with gzip.open(output/(key+'.json.gz'),'wt',encoding='utf-8') as f: json.dump(bank,f,allow_nan=False)
    write(output/'native-detections.json',coco)
    stems=list(banks['candidates'])
    native_score=native_evaluate(coco,[ds.get_data_info(i)['img_id'] for i in range(len(stems))])
    if memory is not None:
        sample_cuda_memory(memory);memory['images']=len(stems)
    write(output/'native-score.json',native_score)
    report={'candidate_family':'cascade','scope':'holdout','training_images':1400,'images':len(stems),'image_stems':stems,
        'classes':list(CLASSES),'checkpoint_sha256':sha(checkpoint),'checkpoint_path':str(Path(checkpoint).resolve()),
        'checkpoint_selection_bias':'best selected on reused H600' if Path(checkpoint).stem=='best' else False,
        'candidate_sha256':sha(output/'candidates.json.gz'),'native_sha256':sha(output/'native-final.json.gz'),
        'fusion_sha256':sha(output/'fusion-candidates.json.gz'),'preview':limit==24,'cpu_probe':cpu_probe,
        'identity':identity(),'geometry':geometry,'native_score_artifact':'native-score.json',
        'native_contract':recipe()['native'],'raw_contract':recipe()['raw'],'fusion_contract':recipe()['fusion'],
        'scores':'softmax of average of three stage logits; background omitted',
        'raw_proposals':'after RPN NMS .7 cap1000; before RCNN NMS; all 12 class scores >.001',
        'native_postprocess_parity_first_image':parity,'cuda_memory':memory,'exit_code':0}
    write(output/'report.json',report)
    return report,native_score


def native_evaluate(detections, image_ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import numpy as np
    gt=COCO(str(DATA/'val.json'))
    if detections:
        dt=gt.loadRes(detections)
    else:
        dt=COCO();dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]};dt.createIndex()
    ev=COCOeval(gt,dt,'bbox');ev.params.imgIds=image_ids;ev.params.catIds=list(range(12))
    ev.evaluate();ev.accumulate();ev.summarize()
    p=ev.eval['precision'][:,:,:,0,2]
    mean=lambda a:float(a[a>=0].mean()) if np.any(a>=0) else 0.
    return {'mAP50-95':mean(p),'AP50':mean(p[0]),'AP75':mean(p[5]),'AP90':mean(p[8]),'AP95':mean(p[9]),
        'per_category':{str(c):{'mAP50-95':mean(p[:,:,c]),'AP50':mean(p[0,:,c]),'AP75':mean(p[5,:,c]),
            'AP90':mean(p[8,:,c]),'AP95':mean(p[9,:,c])} for c in range(12)},
        'protocol':'COCOeval native, original COCO conversion; native score .05/NMS .5/max100','images':len(image_ids)}


def cpu(a):
    import psutil
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1': raise ValueError('CPU must hide CUDA')
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch=runtime();random.seed(recipe()['seed']);torch.manual_seed(recipe()['seed'])
    import numpy as np
    np.random.seed(recipe()['seed'])
    from r18_ops import check
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    ops=check('cpu')
    # Read the true training tensor before using a small diagnostic image.
    actual=dataset(True)[0]
    contract={'tensor':list(actual['inputs'].shape),'metadata':actual['data_samples'].metainfo,
              'labels':actual['data_samples'].gt_instances.labels.tolist()}
    model,config=build_model('cpu',cpu_probe=True);migration=transfer(model)
    batch=next(iter(loader(dataset(True,True),True)))
    opt=optimizer(model);sched=scheduler(opt);scaler=torch.amp.GradScaler('cuda',enabled=False)
    model.train();data=model.data_preprocessor(batch,True)
    loss,details=model.parse_losses(model(**data,mode='loss'))
    if not torch.isfinite(loss): raise ValueError('Nonfinite CPU loss')
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('Nonfinite CPU gradients')
    before=model.roi_head.bbox_head[2].fc_cls.weight.detach().clone()
    opt.step();sched.step();opt.zero_grad(set_to_none=True)
    if torch.equal(before,model.roi_head.bbox_head[2].fc_cls.weight): raise ValueError('No detector optimizer update')
    save_checkpoint(out/'probe.pth',model,opt,scaler,sched,0,1,-1.)
    expected=model.roi_head.bbox_head[2].fc_cls.weight.detach().clone()
    expected_momentum=next(iter(opt.state.values()))['momentum_buffer'].clone()
    with torch.no_grad():model.roi_head.bbox_head[2].fc_cls.weight.add_(1.)
    saved=restore(out/'probe.pth',model,opt,scaler,sched)
    torch.testing.assert_close(model.roi_head.bbox_head[2].fc_cls.weight,expected,rtol=0,atol=0)
    torch.testing.assert_close(next(iter(opt.state.values()))['momentum_buffer'],expected_momentum,rtol=0,atol=0)
    if saved['updates']!=1 or sched.last_epoch!=1 or not opt.state: raise ValueError('CPU resume contract failed')
    report,native=export(model,out/'export',out/'probe.pth',limit=1,cpu_probe=True)
    write(out/'cpu_admission.json',{'cpu_passed':True,'cuda_admitted':False,'ops':ops,'transfer':migration,
        'real_training_preprocess':contract,'probe_model_config':config,'probe_loss':float(loss.detach()),
        'probe_scope':'one real Train1400 image at256x448; RPN64, samples32; FP32 full model forward/backward/update/save/restore; one H600 native/export',
        'not_executed':['full-resolution detector backward','CUDA','AMP numerical execution','full H600 inference'],
        'amp_static':{'enabled':recipe()['amp'],'dtype':'float16','RoIAlign':'torchvision, aligned; feature extractor casts RoIs/features to FP32'},
        'cuda_initialized':torch.cuda.is_initialized(),
        'rss_mib':psutil.Process().memory_info().rss/2**20,'identity':identity(),'export':report})


def authorize(a, operation):
    from r18_control import check_approval
    check_approval(a.approval,operation)
    if os.environ.get('MMD_R18_GPU_LEASE') != 'owned': raise ValueError('Use approved R18 launcher with held GPU lease')


def fit(a):
    if a.until_epoch not in (None,1,2):raise ValueError('Only full epoch1/2 Smoke endpoints are authorized')
    authorize(a,'cascade_smoke' if a.until_epoch else 'cascade_train')
    torch=runtime();import numpy as np
    cfg=recipe();random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if not torch.cuda.is_available(): raise CascadeAdmissionError('CUDA unavailable')
    out=a.output
    if not a.resume:
        out.mkdir(parents=True,exist_ok=False)
    elif not out.is_dir(): raise FileNotFoundError(out)
    model,model_cfg=build_model('cuda');opt=optimizer(model);sched=scheduler(opt)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['amp'],init_scale=cfg['amp_initial_scale']);epoch=0;updates=0;best=-1.
    if a.resume:
        ck=restore(out/'last.pth',model,opt,scaler,sched);epoch=ck['epoch'];updates=ck['updates'];best=ck['best']
        history=[json.loads(x) for x in (out/'epochs.jsonl').read_text().splitlines()]
        if not history or history[-1]['epoch']!=epoch or history[-1]['updates']!=updates:
            raise ValueError('Incomplete epoch lifecycle after checkpoint: preserve failed validation and inspect before resume')
        write(out/f'restored-epoch{epoch}.json',{'epoch':epoch,'updates':updates,'scheduler':sched.state_dict(),
            'scaler':scaler.state_dict(),'optimizer_states':len(opt.state),'identity':identity()})
    else:
        write(out/'transfer.json',transfer(model));write(out/'model-config.json',model_cfg);write(out/'recipe.json',cfg)
    if not a.until_epoch:
        admission=read(a.smoke)
        if not admission.get('admitted') or admission['identity']!=identity(): raise ValueError('Matching CUDA admission required')
    from r18_ops import check
    write(out/'cuda-ops.json',check('cuda'))
    dl=loader(dataset(True),True);end=a.until_epoch or cfg['epochs']
    if epoch==end:
        history=[json.loads(x) for x in (out/'epochs.jsonl').read_text().splitlines()]
        if not history or history[-1]['epoch']!=end or history[-1]['updates']!=updates:
            raise ValueError('Checkpoint epoch completed but lifecycle record is incomplete; inspect failed validation')
        if end==cfg['epochs']:
            if not (out/'final.pth').exists():os.link(out/'last.pth',out/'final.pth')
            write(out/'complete.json',history[-1])
        return
    if not epoch<end<=cfg['epochs']: raise ValueError('Invalid continuation epoch')
    for e in range(epoch,end):
        started=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);loss_sum=0.
        training_memory=start_cuda_memory('training');phase_memory={'training':training_memory};applied=0
        for i,packed in enumerate(dl):
            data=model.data_preprocessor(packed,True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=cfg['amp']):
                loss,_=model.parse_losses(model(**data,mode='loss'))
            if not torch.isfinite(loss): raise CascadeAdmissionError('Nonfinite training loss')
            scaler.scale(loss/8).backward();loss_sum+=float(loss.detach())
            if (i+1)%8==0 or i+1==len(dl):
                scaler.unscale_(opt)
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise CascadeAdmissionError('Nonfinite unscaled gradient; no silent skipped updates')
                scaler.step(opt);scaler.update();sched.step();opt.zero_grad(set_to_none=True);updates+=1;applied+=1
            if i%20==0:sample_cuda_memory(training_memory)
        torch.cuda.synchronize()
        sample_cuda_memory(training_memory);training_memory['images']=len(dl.dataset)
        elapsed=time.perf_counter()-started
        save_checkpoint(out/'last.pth',model,opt,scaler,sched,e+1,updates,best)
        if (e+1)%cfg['validation_interval']==0 or e+1==cfg['epochs']:
            validation_checkpoint=out/f'validation-epoch{e+1:03}.pth'
            os.link(out/'last.pth',validation_checkpoint)
            validation,score=export(model,out/f'validation-epoch{e+1:03}',validation_checkpoint,memory_phase='validation')
            phase_memory['validation']=validation['cuda_memory']
            if score['mAP50-95']>best:
                best=score['mAP50-95'];save_checkpoint(out/'best.pth',model,opt,scaler,sched,e+1,updates,best)
            save_checkpoint(out/'last.pth',model,opt,scaler,sched,e+1,updates,best)
        if e+1 in cfg['checkpoint_epochs']:
            os.link(out/'last.pth',out/f'epoch{e+1:03}.pth')
        record={'epoch':e+1,'updates':updates,'applied_updates':applied,'mean_loss':loss_sum/len(dl),
            'planned_epochs':cfg['epochs'],'planned_updates':training_schedule()['total_updates'],
            'train_seconds':elapsed,'epoch_with_validation_seconds':time.perf_counter()-started,
            'peak_reserved_mib':max(r['peak_reserved_mib'] for r in phase_memory.values()),
            'peak_allocated_mib':max(r['peak_allocated_mib'] for r in phase_memory.values()),
            'device_total_mib':training_memory['device_total_mib'],
            'minimum_free_mib':min(r['minimum_free_mib'] for r in phase_memory.values()),'cuda_memory':phase_memory,
            'lr':opt.param_groups[0]['lr'],'scaler':scaler.state_dict(),'identity':identity()}
        with (out/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        write(out/'progress.json',record)
        if a.stop_file and a.stop_file.exists(): raise SystemExit(75)
    if end==cfg['epochs']:
        os.link(out/'last.pth',out/'final.pth');write(out/'complete.json',record)


def collect(a):
    authorize(a,'cascade_smoke' if a.preview else 'cascade_train')
    runtime();model,_=build_model('cuda');checkpoint=restore(a.checkpoint,model)
    validate_export_endpoint(checkpoint,a.checkpoint.stem,a.preview)
    export(model,a.output,a.checkpoint,limit=24 if a.preview else None)


def admit(a):
    cfg=recipe();out=a.output
    history=[json.loads(x) for x in (a.run/'epochs.jsonl').read_text().splitlines()]
    if [r['epoch'] for r in history]!=[1,2] or any(r['applied_updates']!=175 for r in history):
        raise ValueError('Two complete epochs required')
    resumed=read(a.run/'restored-epoch1.json')
    current=identity()
    if any(r['identity']!=current for r in history) or resumed['identity']!=current:
        raise ValueError('Smoke training/restore runtime identity differs')
    if resumed['updates']!=175 or history[1]['updates']!=350 or not resumed['optimizer_states']:
        raise ValueError('Restore did not advance full lifecycle')
    report=read(out/'report.json');score=read(a.score/'report.json')
    validation=read(a.run/'validation-epoch002/report.json')
    memory=smoke_memory(history,validation,report)
    native=read(a.run/'validation-epoch002/native-score.json')
    ops=read(a.run/'cuda-ops.json')
    if report['identity']!=current or validation['identity']!=current:
        raise ValueError('Smoke exporter identity differs')
    if sha(a.run/'last.pth')!=report['checkpoint_sha256']:
        raise ValueError('Smoke checkpoint differs from scored export')
    if (validation['images']!=600 or native['images']!=600 or ops['device']!='cuda'
        or not ops['roi_align_forward_backward'] or not ops['class_nms']):
        raise ValueError('Full native validation / CUDA operators incomplete')
    if report['images']!=24 or sha(out/'candidates.json.gz')!=report['candidate_sha256']:
        raise ValueError('Smoke export coverage/hash differs')
    if (score.get('exit_code')!=0 or score['images']!=24 or not score['health_only']
        or score['candidate_sha256']!=report['candidate_sha256']
        or score['checkpoint_sha256']!=report['checkpoint_sha256']):raise ValueError('Smoke scoring failed or mismatched')
    write(a.run/'cuda_admission.json',{'admitted':True,'identity':identity(),'epochs':history,
        'resume':resumed,'export':report,'score_sha256':sha(a.score/'report.json'),
        'schedule':training_schedule(),'cuda_memory':memory,
        'estimated_train_hours':cfg['epochs']*sum(r['epoch_with_validation_seconds'] for r in history)/2/3600,
        'estimated_training_only_hours':cfg['epochs']*sum(r['train_seconds'] for r in history)/2/3600,
        'estimate_excludes':'Final/Best export and fixed scoring; no healthy wall-clock cutoff'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['cpu','fit','collect','admit'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--run',type=Path);p.add_argument('--score',type=Path)
    p.add_argument('--approval',type=Path);p.add_argument('--checkpoint',type=Path);p.add_argument('--smoke',type=Path)
    p.add_argument('--resume',action='store_true');p.add_argument('--preview',action='store_true')
    p.add_argument('--until-epoch',type=int,choices=(1,2));p.add_argument('--stop-file',type=Path)
    p.add_argument('--failure-report',type=Path);p.add_argument('--stage-id')
    a=p.parse_args()
    try:
        globals()[a.mode](a)
    except Exception as error:
        if a.failure_report is not None:
            if a.failure_report.exists():raise FileExistsError(a.failure_report) from error
            write(a.failure_report,failure_record(error,a.stage_id,a.mode))
        raise


if __name__=='__main__':main()
