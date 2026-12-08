"""Read-only RF export audit. No training, production changes, or parameter search."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from e05_competition_eval import Box, CLASSES, read_labels, score_competition
from r11_candidate_eval import _read_rows
from r4b_collect_candidates import digest, save_candidates

DEFAULT_CACHE = Path('runs/val/mmd-r12-jobs/job-20261128-201216/rf-candidates/candidates.json.gz')
RUN = 'mmd-r12-rf-M-1024-b2-a8-20261127-221714-train'


def overlaps(a, b):
    a = np.asarray([x.xyxy for x in a]).reshape(-1, 4)
    b = np.asarray([x.xyxy for x in b]).reshape(-1, 4)
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    intersection = wh.prod(2)
    union = np.prod(a[:, 2:]-a[:, :2], 1)[:, None] + np.prod(b[:, 2:]-b[:, :2], 1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def coverage(truth, bank):
    values = []
    for stem, gt in truth.items():
        rows = bank[stem]
        mat = overlaps(gt, rows)
        same = np.array([g.category for g in gt])[:, None] == np.array([b.category for b in rows])[None, :]
        values.extend((mat * same).max(1).tolist() if rows else [0.] * len(gt))
    return {'gt':len(values), 'oracle_same_class_recall':{str(t):float(np.mean(np.array(values) >= t)) for t in (.5,.75,.9,.95)}}


def inclusive_ap(truth, bank, global_cap):
    """COCO-style all-area AP on ordinary non-crowd GT; not the native evaluator."""
    result = []
    for category in range(12):
        gt = {s:[b for b in rows if b.category == category] for s,rows in truth.items()}
        count = sum(map(len, gt.values()))
        ranked = []
        for stem, rows in bank.items():
            rows = sorted(rows, key=lambda b:-b.confidence)
            if global_cap: rows = rows[:100]
            rows = [b for b in rows if b.category == category][:100]
            mat = overlaps(rows, gt[stem])
            ranked.extend((b.confidence, stem, mat[i]) for i,b in enumerate(rows))
        ranked.sort(key=lambda r:-r[0])
        aps = []
        for threshold in np.arange(.5,.951,.05):
            used = {s:set() for s in gt}; matched=[]
            for _,s,ious in ranked:
                options = [(v,i) for i,v in enumerate(ious) if i not in used[s] and v >= threshold-1e-12]
                if options:
                    _,i=max(options);used[s].add(i);matched.append(1)
                else: matched.append(0)
            tp = np.cumsum(matched); recall = tp/max(count,1)
            precision = tp/np.arange(1,len(tp)+1)
            envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(tp) else precision
            ids = np.searchsorted(recall, np.linspace(0,1,101), side='left')
            padded = np.r_[envelope, 0.]
            aps.append(float(padded[ids].mean()) if count else 0.)
        result.append(aps)
    ap = np.mean(result, axis=0)
    return {'mAP50-95':float(ap.mean()),'AP50':float(ap[0]),'AP75':float(ap[5]),'AP90':float(ap[8]),'AP95':float(ap[9])}


def offline(a):
    bank = _read_rows(a.cache)
    truth = {s:read_labels(a.labels/f'{s}.txt')[0] for s in bank}
    top = {s:sorted(v,key=lambda b:-b.confidence)[:100] for s,v in bank.items()}
    rows = [b for v in bank.values() for b in v]
    duplicates = sum(len(v)-len({tuple(b.xywh) for b in v}) for v in bank.values())
    boundary = sum(any(abs(v)<1e-7 or abs(v-1)<1e-7 for v in b.xyxy) for b in rows)
    result = {'candidate_sha256':digest(a.cache),'images':len(bank),'rows':len(rows),
        'rows_per_image':dict(Counter(map(len,bank.values()))),
        'confidence_quantiles':dict(zip(map(str,[0,.1,.5,.9,.99,1]),map(float,np.quantile([b.confidence for b in rows],[0,.1,.5,.9,.99,1])))),
        'scores_above':{str(t):sum(b.confidence>t for b in rows) for t in (.001,.01,.1,.5)},
        'class_counts':dict(Counter(CLASSES[b.category] for b in rows)),
        'repeated_exact_geometry_excess':duplicates,
        'same_class_exact_geometry_excess':sum(len(v)-len({(b.category,*b.xywh) for b in v}) for v in bank.values()),
        'boundary_touch_rows':boundary,
        'high_score_center_4x4':np.histogram2d([b.xywh[0] for b in rows if b.confidence>.1],[b.xywh[1] for b in rows if b.confidence>.1],bins=4,range=[[0,1],[0,1]])[0].astype(int).tolist(),
        'raw_coverage':coverage(truth,bank),'global100_coverage':coverage(truth,top),
        'competition':score_competition(truth,bank),
        'inclusive_AP_global100':inclusive_ap(truth,bank,True),
        'inclusive_AP_perclass100':inclusive_ap(truth,bank,False),
        'limitation':'inclusive AP is a no-ignore diagnostic; not official COCO evaluator replay. Pre-clip candidates not retained.'}
    return result


def tensor_summary(x):
    import torch
    dtype=str(x.dtype)
    x=x.detach().float().cpu().contiguous()
    from hashlib import sha256
    return {'shape':list(x.shape),'dtype':dtype,'sha256_float32':sha256(x.numpy().tobytes()).hexdigest(),'min':float(x.min()),'max':float(x.max())}


def cuda(a):
    import torch
    from PIL import Image
    from rfdetr import RFDETR
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule
    import r12_rfdetr as rf
    from r12_rf_export_recovery import convert_detections
    from r12_rf_parity_evidence import cpu, plain, input_record, callback_targets
    from hashlib import sha256
    recovering=a.mode=='recover'
    rf.environment()
    rf.inspect_checkpoint(argparse.Namespace(name=RUN, profile='M-1024-b2-a8'), complete=True)
    run = rf.ROOT/'runs/rgbdt'/RUN
    checkpoint = run/('last.ckpt' if a.weights=='final' else 'checkpoint_best_ema.pth')
    if a.weights=='final' and digest(checkpoint)!='ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896':
        raise ValueError('Final checkpoint changed')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=RFDETR.from_checkpoint(checkpoint,trust_checkpoint=True,device='cuda')
    if a.weights=='final':
        ema=next(v['average_model_state_dict'] for v in saved['callbacks'].values() if 'average_model_state_dict' in v)
        state={k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')}
    else: state=saved['model']
    model.model.model.load_state_dict(state,strict=True)
    state_hash=sha256()
    for k,v in model.model.model.state_dict().items():
        if not torch.equal(v.cpu(),state[k].to(dtype=v.dtype).cpu()): raise ValueError('Weight mismatch: '+k)
        state_hash.update(k.encode());state_hash.update(v.detach().cpu().contiguous().numpy().tobytes())
    ema_identity={'checkpoint_epoch_raw':int(saved['epoch']),'completed_epochs':int(saved['epoch'])+1,
                  'all_state_tensors_equal':True,'tensors':len(state),'loaded_state_sha256':state_hash.hexdigest(),
                  'source':'callbacks.average_model_state_dict.module.model' if a.weights=='final' else 'model'}
    # from_checkpoint keeps the detector on CPU until predict() performs its
    # lazy device transfer. Native forward runs first, so transfer explicitly.
    model.model.model.to('cpu' if recovering else 'cuda').eval()
    if not recovering and any(p.device.type!='cuda' for p in model.model.model.parameters()):
        raise ValueError('Native detector is not fully on CUDA')
    if list(model.class_names)!=list(CLASSES): raise ValueError('Inference class order differs')
    config=json.loads((run/'r12_config.json').read_bytes())
    actual_config=model.model_config.model_dump(mode='json')
    config_diff={k:[v,actual_config.get(k)] for k,v in config['model'].items() if actual_config.get(k)!=v}
    non_forward={'pretrain_weights','device','gradient_checkpointing','fused_optimizer','license','model_name'}
    unexpected=set(config_diff)-non_forward
    if unexpected: raise ValueError('Forward model config mismatch: '+str({k:config_diff[k] for k in unexpected}))
    tc=TrainConfig(**{**config['train'],'dataset_dir':str(rf.DATA),'num_workers':0,'eval_batch_size':1})
    data=RFDETRDataModule(model.model_config,tc);data.setup('validate')
    loader=data.val_dataloader(); dataset=loader.dataset
    if getattr(dataset,'cat2label',None) not in (None,dict(enumerate(range(12)))):
        raise ValueError('Unexpected category remapping')
    cache=_read_rows(a.cache)
    annotation=json.loads((rf.DATA/'valid/_annotations.coco.json').read_bytes())
    images={x['id']:x for x in annotation['images']}
    branches=('native_fp32','native_amp','predict_default')
    bank={k:{} for k in branches}
    records=[]; captured=[]; raw_captured=[]; full_inputs=[]; backbone_inputs=[]; post_captured=[]
    def hook(_m,args):
        x=args[0]
        tensor=x.tensors if hasattr(x,'tensors') else x
        captured.append({'input':tensor_summary(tensor),'mask':tensor_summary(x.mask) if getattr(x,'mask',None) is not None else None,'no_padding':getattr(x,'no_padding',None)})
        full_inputs.append(input_record(x))
    def backbone_hook(_m,args):
        backbone_inputs.append(input_record(args[0]))
    def post_hook(_m,_args,output):
        post_captured.append(cpu(output))
    def output_hook(_m,_args,output):
        raw_captured.append({k:v.detach().cpu() for k,v in output.items() if k in ('pred_logits','pred_boxes')})
    handle=model.model.model.register_forward_pre_hook(hook)
    output_handle=model.model.model.register_forward_hook(output_hook)
    backbone_handle=model.model.model.backbone.register_forward_pre_hook(backbone_hook)
    post_handle=model.model.postprocess.register_forward_hook(post_hook)
    module_state={name:{'type':type(module).__name__,'training':module.training,
                       'attributes':{k:v for k,v in vars(module).items() if not k.startswith('_') and isinstance(v,(str,int,float,bool,type(None)))}}
                  for name,module in model.model.model.named_modules()}
    if not recovering:(a.output/'module-state.json').write_text(json.dumps(module_state,indent=2)+'\n')
    with torch.inference_mode():
        for index,batch in enumerate(loader):
            if index>=a.limit: break
            samples,targets=batch
            targets=list(targets)
            target=targets[0]
            image_id=int(target['image_id'].item())
            img=images[image_id];stem=Path(img['file_name']).stem
            yolo=read_labels(rf.ROOT/'datasets/Train2000/labels'/f'{stem}.txt')[0]
            gt_evidence={'loader_targets':cpu(targets),'callback_targets':callback_targets(targets,tc,dataset),
                        'coco_annotations':[x for x in annotation['annotations'] if x['image_id']==image_id],
                        'yolo_gt':[[b.category,*b.xywh] for b in yolo]}
            if recovering:
                saved_gt=torch.load(a.output/f'{stem}-gt.pt',map_location='cpu',weights_only=False)
                if plain(saved_gt)!=plain(gt_evidence):raise ValueError('Saved GT differs from official loader')
            else:torch.save(gt_evidence,a.output/f'{stem}-gt.pt')
            size=torch.stack([t['orig_size'] for t in targets]).to('cpu' if recovering else 'cuda')
            if not recovering:samples=samples.to('cuda')
            row={'stem':stem,'image_id':image_id,'orig_size':size.cpu().tolist(),'stages':{}}
            for kind in branches:
                captured.clear(); raw_captured.clear(); full_inputs.clear(); backbone_inputs.clear(); post_captured.clear()
                if recovering:
                    from types import SimpleNamespace
                    inp=torch.load(a.output/f'{stem}-{kind}-input.pt',map_location='cpu',weights_only=False)
                    full_inputs.extend(inp['model_inputs']);backbone_inputs.extend(inp['backbone_inputs'])
                    raw_captured.extend(torch.load(a.output/f'{stem}-{kind}-raw.pt',map_location='cpu',weights_only=False))
                    post=torch.load(a.output/f'{stem}-{kind}-post.pt',map_location='cpu',weights_only=False)
                    post_captured.append([post])
                    for x in full_inputs:captured.append({'input':tensor_summary(x['tensor']),'mask':tensor_summary(x['mask']) if x['mask'] is not None else None,'no_padding':x['no_padding']})
                    detections=SimpleNamespace(xyxy=post['boxes'].float().numpy(),confidence=post['scores'].float().numpy(),class_id=post['labels'].numpy())
                elif kind=='predict_default':
                    with Image.open(rf.DATA/'valid'/img['file_name']) as image:
                        detections=model.predict(image.convert('RGB'),threshold=0.,include_source_image=False)
                else:
                    with torch.autocast('cuda',dtype=torch.float16,enabled=kind=='native_amp'):
                        raw=model.model.model(samples)
                        post=model.model.postprocess(raw,size)[0]
                    from types import SimpleNamespace
                    detections=SimpleNamespace(xyxy=post['boxes'].float().cpu().numpy(),confidence=post['scores'].float().cpu().numpy(),class_id=post['labels'].cpu().numpy())
                if not recovering:
                    torch.save(raw_captured,a.output/f'{stem}-{kind}-raw.pt')
                    torch.save({'model_inputs':full_inputs,'backbone_inputs':backbone_inputs,'target_sizes':cpu(size)},a.output/f'{stem}-{kind}-input.pt')
                before=np.asarray(detections.xyxy).copy()
                boxes=convert_detections(detections,img['width'],img['height'])
                bank[kind][stem]=boxes
                clipped=before.copy();clipped[:,[0,2]]=clipped[:,[0,2]].clip(0,img['width']);clipped[:,[1,3]]=clipped[:,[1,3]].clip(0,img['height'])
                if len(post_captured)!=1: raise ValueError('Expected one official postprocess invocation')
                if not recovering:torch.save(post_captured[0][0],a.output/f'{stem}-{kind}-post.pt')
                row['stages'][kind]={'forward_inputs':list(captured),'rows_before':len(before),'rows_after':len(boxes),
                    'changed_by_clip':int(np.any(before!=clipped,axis=1).sum()),
                    'backbone_input':{'shape':list(backbone_inputs[0]['tensor'].shape),'dtype':backbone_inputs[0]['dtype'],
                                      'no_padding':backbone_inputs[0]['no_padding'],'padding_pixels':int(backbone_inputs[0]['mask'].sum()) if backbone_inputs[0]['mask'] is not None else None},
                    'raw_output':{k:tensor_summary(v) for k,v in raw_captured[-1].items()},
                    'class_counts_before':dict(Counter(map(int,detections.class_id))),
                    'reserved':int((np.asarray(detections.class_id)==12).sum()),
                    'zero_area_after_clip':int(((clipped[:,2]<=clipped[:,0])|(clipped[:,3]<=clipped[:,1])).sum())}
                if kind=='predict_default' and a.weights=='final':
                    ref=cache[stem]
                    actual=np.array([[b.category,*b.xywh,b.confidence] for b in boxes])
                    old=np.array([[b.category,*b.xywh,b.confidence] for b in ref])
                    row['default_vs_saved']={'same_shape':actual.shape==old.shape,'max_abs':float(np.max(np.abs(actual-old))) if actual.shape==old.shape else None,
                                             'exact':np.array_equal(actual,old)}
            row['raw_differences']={}
            ref=torch.load(a.output/f'{stem}-native_fp32-raw.pt',weights_only=False)[-1]
            for kind in ('native_amp','predict_default'):
                other=torch.load(a.output/f'{stem}-{kind}-raw.pt',weights_only=False)[-1]
                row['raw_differences'][kind]={k:{'mean_abs':float((ref[k].float()-other[k].float()).abs().mean()),'max_abs':float((ref[k].float()-other[k].float()).abs().max())} for k in ref}
            records.append(row)
    handle.remove(); output_handle.remove();backbone_handle.remove();post_handle.remove()
    gt={s:read_labels(rf.ROOT/'datasets/Train2000/labels'/f'{s}.txt')[0] for s in bank['native_fp32']}
    for name,values in bank.items():
        if recovering:
            if values!=_read_rows(a.output/f'{name}.json.gz'):raise ValueError('Saved candidates differ from saved post: '+name)
        else:save_candidates(a.output/f'{name}.json.gz',values)
    import rfdetr,inspect
    package=Path(rfdetr.__file__).parent
    source_files=('training/coco_map.py','training/callbacks/coco_eval.py','training/module_model.py','training/module_data.py',
                  'models/postprocess.py','models/lwdetr.py','models/transformer.py','models/backbone/backbone.py',
                  'models/backbone/dinov2_with_windowed_attn.py','datasets/coco.py','datasets/_torchvision.py','utilities/tensors.py','detr.py','config.py')
    result={'protocol':'mmd-r12-rf-parity-evidence-v2','branches':list(branches),
        'checkpoint_sha256':digest(checkpoint),'weights':a.weights,'ema_identity':ema_identity,'model_config':actual_config,
        'train_config':tc.model_dump(mode='json'),'config_differences':config_diff,'class_names':list(model.class_names),
        'config_difference_policy':'All saved model fields compared; only load/device/training-only metadata exceptions permitted',
        'runtime':{'float32_matmul_precision':torch.get_float32_matmul_precision(),'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
                   'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'model_training':model.model.model.training,
                   'parameter_dtypes':dict(Counter(str(p.dtype) for p in model.model.model.parameters())),
                   'export_is_method':callable(getattr(model.model.model,'export',None)),'optimized':bool(getattr(model.model,'_is_optimized',False)),
                   'metadata_recovered_on_cpu':recovering},
        'installed_source_sha256':{n:digest(package/n) for n in source_files},
        'experiment_source_sha256':{n:digest(Path(n)) for n in ('r12_rf_parity_audit.py','r12_rf_parity_evidence.py')},
        'cache_sha256':digest(a.cache),'category_mapping':{'cat2label':getattr(dataset,'cat2label',None),'label2cat':getattr(dataset,'label2cat',None)},
        'categories':annotation['categories'],'postprocess_num_select':model.model.postprocess.num_select,'dataset_transforms':repr(getattr(dataset,'_transforms',None)),
        'records':records,
        'note':'small subset diagnoses consistency, not full H600 model quality; no production files changed'}
    (a.output/'inference.json').write_text(json.dumps(plain(result),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('offline','cuda','recover','replay'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--labels',type=Path,default=Path('runs/data/r11-ir-uint8/Train2000/labels'))
    p.add_argument('--limit',type=int,default=6);p.add_argument('--weights',choices=('final','best'),default='final')
    a=p.parse_args()
    if a.limit<1: p.error('--limit must be positive')
    if a.mode=='replay':
        from r12_rf_parity_evidence import replay
        replay(a.output);print(json.dumps({'output':str(a.output/'audit.json')}));return
    if a.mode=='recover':
        if (a.output/'inference.json').exists():raise FileExistsError('Inference metadata already exists')
    else:a.output.mkdir(parents=True,exist_ok=False)
    result=offline(a) if a.mode=='offline' else cuda(a)
    if a.mode=='offline':(a.output/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(a.output/('inference.json' if a.mode=='cuda' else 'audit.json'))}))

if __name__=='__main__':main()
