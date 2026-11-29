"""Test-only adapter around the exact R12 native validation loader and AMP path."""
import gzip
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
from types import SimpleNamespace

from e05_competition_eval import Box, CLASSES
from r4b_collect_candidates import digest, inputs, save_candidates
from r12_rf_export_recovery import convert_detections
from r14_v09_submission import ROOT, REFERENCE, RF_RUN, RF_SHA, RF_STATE, recipe, rf_reference, rf_cache, read, dump, stop


def cpu(value):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    return value


def prepare_layout(root,images,train_annotation):
    """Only unlabelled eval images; train annotation supplies the existing label map."""
    from PIL import Image
    doc={'images':[],'annotations':[],'categories':read(train_annotation)['categories']}
    image_hashes={}
    for i,path in enumerate(images,1):
        with Image.open(path) as im:w,h=im.size
        doc['images'].append({'id':i,'file_name':str(path.resolve()),'width':w,'height':h})
        image_hashes[path.stem]=digest(path)
    for folder in ['train','valid']:(root/folder).mkdir(parents=True,exist_ok=True)
    train=root/'train/_annotations.coco.json';val=root/'valid/_annotations.coco.json'
    expected=train_annotation.read_bytes()
    if train.exists() and train.read_bytes()!=expected:raise ValueError('Label mapping annotation changed')
    train.write_bytes(expected)
    if val.exists() and read(val)!=doc:raise ValueError('Test image layout changed')
    dump(val,doc)
    return doc,image_hashes


def collect(a):
    import torch
    import r12_rfdetr as rf
    from rfdetr import RFDETR
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule

    plan=recipe();ref=rf_reference()
    images,image_hash=inputs('test',a.dataset);stems=[p.stem for p in images]
    official=read(a.v08_result/'test_ids.json')
    if stems!=[Path(n).stem for n in official]:raise ValueError('RF images differ from official V08 IDs')
    if (a.rf_cache/'report.json').exists():
        rf_cache(a,stems,image_hash);print('Verified RF native cache; no CUDA inference');return
    rf.environment()
    checkpoint=ROOT/'runs/rgbdt'/RF_RUN/'last.ckpt'
    checked=rf.inspect_checkpoint(SimpleNamespace(name=RF_RUN,profile='M-1024-b2-a8'),complete=True)
    if checked['checkpoint_sha256']!=RF_SHA:raise ValueError('RF Final mismatch')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    ema=next(v['average_model_state_dict'] for v in saved['callbacks'].values() if 'average_model_state_dict' in v)
    state={k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')}
    model=RFDETR.from_checkpoint(checkpoint,trust_checkpoint=True,device='cuda')
    model.model.model.load_state_dict(state,strict=True)
    fingerprint=sha256()
    for k,v in model.model.model.state_dict().items():
        if not torch.equal(v.cpu(),state[k].to(dtype=v.dtype).cpu()):raise ValueError('RF EMA state mismatch: '+k)
        fingerprint.update(k.encode());fingerprint.update(v.detach().cpu().contiguous().numpy().tobytes())
    if fingerprint.hexdigest()!=RF_STATE or len(state)!=510:raise ValueError('RF EMA fingerprint differs')
    mc=model.model_config.model_dump(mode='json')
    if {k:v for k,v in mc.items() if k!='pretrain_weights'}!={k:v for k,v in ref['model_config'].items() if k!='pretrain_weights'}:raise ValueError('RF native model config differs')
    if list(model.class_names)!=list(CLASSES):raise ValueError('RF class order differs')
    model.model.model.to('cuda').eval()
    a.rf_cache.mkdir(parents=True,exist_ok=True);(a.rf_cache/'images').mkdir(exist_ok=True)
    config=read(ROOT/'runs/rgbdt'/RF_RUN/'r12_config.json')
    original=TrainConfig(**{**config['train'],'dataset_dir':str(rf.DATA),'num_workers':0,'eval_batch_size':1})
    if original.model_dump(mode='json')!=ref['train_config']:raise ValueError('R12 native loader configuration differs')
    train_annotation=rf.DATA/'train/_annotations.coco.json'
    doc,image_hashes=prepare_layout(a.rf_cache/'loader-data',images,train_annotation)
    identity={'recipe_sha256':digest(ROOT/'mmd_r14_v09.json'),'checkpoint_sha256':RF_SHA,
        'loaded_state_sha256':RF_STATE,'image_list_sha256':image_hash,'input_sha256':image_hashes,
        'reference_report_sha256':digest(REFERENCE),'model_config':mc,'original_train_config':ref['train_config'],
        'collector_sha256':digest(ROOT/'r14_v09_rf_native.py')}
    ip=a.rf_cache/'identity.json'
    if ip.exists() and read(ip)!=identity:raise ValueError('Partial RF cache identity differs; preserve it')
    dump(ip,identity)

    def module(root):
        tc=TrainConfig(**{**original.model_dump(mode='json'),'dataset_dir':str(root)})
        data=RFDETRDataModule(model.model_config,tc);data.setup('validate')
        return data,data.val_dataloader()

    def infer(samples,targets,w,h):
        sizes=torch.stack([t['orig_size'] for t in targets]).to('cuda')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            raw=model.model.model(samples.to('cuda'))
            post=model.model.postprocess(raw,sizes)[0]
        post=cpu(post)
        det=SimpleNamespace(xyxy=post['boxes'].float().numpy(),confidence=post['scores'].float().numpy(),class_id=post['labels'].numpy())
        return post,convert_detections(det,w,h)

    # Necessary migration smoke: empty-target test adapter vs official labelled
    # loader on the original six fixed H600 images, plus saved native AMP outputs.
    audit_path=a.rf_cache/'native_contract_audit.json'
    if not audit_path.exists():
        original_data=RFDETRDataModule(model.model_config,original);original_data.setup('validate')
        ann=read(rf.DATA/'valid/_annotations.coco.json');lookup={r['id']:r for r in ann['images']}
        batches=list(islice(original_data.val_dataloader(),6))
        probe_images=[rf.DATA/'valid'/lookup[int(ts[0]['image_id'].item())]['file_name'] for _,ts in batches]
        prepare_layout(a.rf_cache/'probe-loader',probe_images,train_annotation)
        probe,loader=module(a.rf_cache/'probe-loader');records=[]
        if probe.val_dataloader().dataset.cat2label!=original_data.val_dataloader().dataset.cat2label:raise ValueError('Test category mapping differs')
        for (samples,targets),(old_samples,old_targets),path in zip(loader,batches,probe_images):
            stop(a)
            if not torch.equal(samples.tensors,old_samples.tensors) or not torch.equal(samples.mask,old_samples.mask):raise ValueError('Test adapter tensor/mask differs: '+path.stem)
            if not torch.equal(targets[0]['orig_size'],old_targets[0]['orig_size']):raise ValueError('Original image size differs')
            h,w=map(int,targets[0]['orig_size'].tolist())
            post,_=infer(samples,targets,w,h)
            previous=torch.load(REFERENCE.parent/'images'/f'{path.stem}.pt',map_location='cpu',weights_only=False)['post']
            differences={k:float((post[k].float()-previous[k].float()).abs().max()) for k in ['boxes','scores','labels']}
            if any(v!=0 for v in differences.values()):raise ValueError('Native smoke saved output differs: '+str(differences))
            records.append({'stem':path.stem,'input_tensor_exact':True,'mask_exact':True,'post_max_abs':differences,
                'tensor_shape':list(samples.tensors.shape),'padding_pixels':int(samples.mask.sum()),'orig_size':[h,w]})
        dump(audit_path,{'passed':True,'checkpoint_sha256':RF_SHA,'loaded_state_sha256':RF_STATE,'records':records,
             'test_adapter':'same official validation DataModule with empty-target image metadata; no evaluation labels used for prediction',
             'new_smoke_forwards':6,'category_mapping':probe.val_dataloader().dataset.cat2label})
        del original_data,probe,loader,batches
    data,loader=module(a.rf_cache/'loader-data')
    lookup={r['id']:r for r in doc['images']};values={};records=[];fresh=0;reused=0
    for samples,targets in loader:
        stop(a);row=lookup[int(targets[0]['image_id'].item())];stem=Path(row['file_name']).stem
        if len(targets[0]['labels'])!=0:raise ValueError('Unexpected Test1000 target labels')
        w,h=row['width'],row['height'];cache=a.rf_cache/'images'/f'{stem}.pt'
        if cache.exists():
            item=torch.load(cache,map_location='cpu',weights_only=False)
            if item['identity_sha256']!=digest(ip) or item['input_sha256']!=image_hashes[stem]:raise ValueError('Per-image RF cache identity differs')
            boxes=[Box(int(r[0]),tuple(r[1:5]),float(r[5])) for r in item['rows']];reused+=1
        else:
            post,boxes=infer(samples,targets,w,h)
            item={'stem':stem,'identity_sha256':digest(ip),'input_sha256':image_hashes[stem],'post':post,
                'rows':[[b.category,*b.xywh,b.confidence] for b in boxes],'orig_size':[h,w],
                'tensor_shape':list(samples.tensors.shape),'padding_pixels':int(samples.mask.sum())}
            temp=cache.with_suffix('.partial-'+uuid_token());torch.save(item,temp);temp.rename(cache);fresh+=1
        values[stem]=boxes;records.append({'stem':stem,'artifact_sha256':digest(cache),'rows':len(boxes)})
        if len(values)%100==0:print(f'V09 RF native {len(values)}/1000; new={fresh}; reused={reused}',flush=True)
    if set(values)!=set(stems):raise ValueError('Incomplete RF test coverage')
    values={s:values[s] for s in stems};save_candidates(a.rf_cache/'candidates.json.gz',values)
    from importlib.metadata import version
    dump(a.rf_cache/'report.json',{'protocol':'mmd-r14-v09-rf-native-test-v1','scope':'test','images':1000,
        'image_stems':stems,'image_list_sha256':image_hash,'checkpoint_sha256':RF_SHA,'loaded_state_sha256':RF_STATE,
        'classes':list(CLASSES),'raw_nms':False,'max_rows':300,'collector_sha256':digest(ROOT/'r14_v09_rf_native.py'),
        'identity_sha256':digest(ip),'candidate_sha256':digest(a.rf_cache/'candidates.json.gz'),
        'native_contract_audit_sha256':digest(audit_path),'inference':plan['rf']['inference'],
        'new_test_forwards':fresh,'reused_test_images':reused,'valid_candidate_rows':sum(map(len,values.values())),
        'records':records,'environment':{n:version(n) for n in ['rfdetr','torch','torchvision','Pillow']}})
    rf_cache(a,stems,image_hash)


def uuid_token():
    from uuid import uuid4
    return uuid4().hex[:8]
