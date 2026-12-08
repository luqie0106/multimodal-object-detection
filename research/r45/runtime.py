"""R45: pinned LT-DETR native training with explicit transfer and clock receipts.

Upstream implementation: LightlyTrain v0.18.0, commit
0d0ec65bea3ef952ae51f93440d9986333dc5b79 (AGPL-3.0).
Only ConvNeXt activation recomputation and class-semantic reset are adaptations.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CLASSES = ['person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle']
HASHES = {
 'large':'03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0',
 'base':'836adb6b5122665a24b6da3ee1720b9f3d0fc3c30cee44cfbd98dcb79fe0809a',
 'small':'8f7109ab406aa92791e4e4ca6249ab9a863734795676c81b91dbd4cc4b1ef387'}

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def write(p, obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)

def append(p,obj):
    with open(p,'a',encoding='utf-8') as f:f.write(json.dumps(obj,allow_nan=False)+'\n')

def data(out, smoke=False, dataset_root=None):
    from r11_deim import prepared
    source=ROOT/'runs/data/mmd-r11-coco';m=prepared(source)
    dataset_root=Path(dataset_root or os.environ.get('MMD_R45_DATASET_ROOT',m['dataset']))
    if not dataset_root.is_dir():raise FileNotFoundError('Relocate dataset with --dataset-root: '+str(dataset_root))
    images=dataset_root/'visible'
    docs={s:json.loads((source/f'{s}.json').read_bytes()) for s in ['train','val']}
    assert [c['name'] for c in docs['train']['categories']]==CLASSES
    assert [c['id'] for c in docs['train']['categories']]==list(range(12))
    assert len(docs['train']['images'])==1400 and len(docs['val']['images'])==600
    assert not ({x['file_name'] for x in docs['train']['images']}&{x['file_name'] for x in docs['val']['images']})
    # Compare an explicit dense/empty/ordinary real sample selection against
    # original labels and immutable image hashes; no data regeneration.
    from e05_competition_eval import read_labels
    from collections import defaultdict
    annotations=defaultdict(list)
    for row in docs['train']['annotations']:annotations[row['image_id']].append(row)
    selected=sorted(docs['train']['images'],key=lambda im:len(annotations[im['id']]))
    checked=[]
    for im in selected[:4]+selected[-4:]:
        stem=Path(im['file_name']).stem;w,h=im['width'],im['height']
        label=dataset_root/'labels'/f'{stem}.txt';ip=images/im['file_name']
        assert digest(ip)==m['input_sha256'][stem]['image'] and digest(label)==m['input_sha256'][stem]['label']
        gt,_=read_labels(label);ann=annotations[im['id']]
        assert len(gt)==len(ann)
        for b,c in zip(gt,ann):
            cx,cy,bw,bh=b.xywh
            assert b.category==c['category_id']
            assert max(abs(x-y) for x,y in zip(c['bbox'],[(cx-bw/2)*w,(cy-bh/2)*h,bw*w,bh*h]))<1e-6
        checked.append(dict(stem=stem,dimensions=[w,h],boxes=len(gt),sha_verified=True))
    # Admission samples are real Train1400; validation subset is loader/export only.
    if smoke:
        d=docs['val'];keep={x['id'] for x in d['images'][:4]}
        d={**d,'images':d['images'][:4],'annotations':[a for a in d['annotations'] if a['image_id'] in keep]}
        write(out/'val4.json',d)
    receipt={'source_annotation_sha256':{s:digest(source/f'{s}.json') for s in docs},'RGB':str(images),'counts':[1400,600],
             'classes':CLASSES,'channels':'RGB only; independent parent; no IR/depth substitution','original_label_checks':checked}
    write(out/'data_identity.json',receipt)
    return {'format':'coco','train':{'annotations':str(source/'train.json'),'images':str(images)},
            'val':{'annotations':str(out/'val4.json' if smoke else source/'val.json'),'images':str(images)}}

def best_state(b):
    a=b.agg_metric_values
    return dict(step=b.step,metric_values=dict(a.metric_values),watch_metric=a.watch_metric,watch_metric_value=a.watch_metric_value,
                watch_metric_mode=a.watch_metric_mode,best_head_name=a.best_head_name,best_head_metric_values=a.best_head_metric_values)

def best_from_state(d):
    from lightly_train._commands import train_task_helpers as H
    from lightly_train._metrics.task_metric import AggregatedMetricValues
    d=dict(d);step=d.pop('step')
    return H.BestAggregatedMetricValues(agg_metric_values=AggregatedMetricValues(**d),step=step)

def source_hashes():
    return {f.name:digest(f) for f in sorted((ROOT/'research/r45').glob('*')) if f.is_file()}

def install_hooks(out, smoke):
    import torch
    import torch.utils.checkpoint
    from lightly_train._models.dinov3.dinov3_src.models.convnext import Block
    from lightly_train._task_models.ltdetr_object_detection.task_model import LTDETRObjectDetection
    from lightly_train._task_models.ltdetr_object_detection.train_model import LTDETRObjectDetectionTrain
    from lightly_train._commands import train_task_helpers as H
    original_block=Block.forward
    def block(self,x):
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(original_block,self,x,use_reentrant=False,preserve_rng_state=True)
        return original_block(self,x)
    Block.forward=block
    # Unlike the upstream truncation hook, reset semantic class heads; MMD IDs
    # are not the first twelve COCO classes. Keep every non-class tensor exact.
    original_load=LTDETRObjectDetection.load_train_state_dict
    def load(self,sd,strict=True,assign=False):
        prefix='ema_model.model.' if any(k.startswith('ema_model.model.') for k in sd) else 'model.'
        source={k[len(prefix):].replace('backbone.backbone.','backbone._model_wrapper._model.'):v for k,v in sd.items() if k.startswith(prefix)}
        current=self.state_dict(); adapted=[]
        for k in list(source):
            if any(z in k for z in ['enc_score_head','dec_score_head','denoising_class_embed']):
                assert k in current,(k,'class key absent')
                source[k]=current[k].detach().clone();adapted.append(k)
        result=original_load(self,{'model.'+k:v for k,v in source.items()},strict=strict,assign=assign)
        actual=self.state_dict();missing=[];different=[]
        for k,v in actual.items():
            if k not in source:missing.append(k)
            elif not torch.equal(v.cpu(),source[k].cpu()):different.append(k)
        unexpected=[k for k in source if k not in actual]
        receipt=dict(keys=len(actual),class_reset=adapted,missing=missing,different=different,unexpected=unexpected,
                     native_missing=list(result.missing_keys),native_unexpected=list(result.unexpected_keys),
                     verified_groups={g:sum(k.startswith(g+'.') for k in actual) for g in ['backbone','encoder','decoder']})
        append(out/'load_receipts.jsonl',receipt)
        assert not missing and not different and not unexpected and not result.missing_keys and not result.unexpected_keys,receipt
        assert adapted and all(receipt['verified_groups'].values())
        return result
    LTDETRObjectDetection.load_train_state_dict=load
    original_opt=LTDETRObjectDetectionTrain.get_optimizer
    tracker={}
    from research.r45.portable_data import PortableSampler, PortableDataset, PortableCollate
    original_loader=H.get_train_dataloader
    def loader(fabric,dataset,batch_size,num_workers,loader_args=None):
        wrapped=PortableDataset(dataset,seed=45,accumulation_steps=16);tracker['wrapped']=wrapped
        # The native command later asks the original dataset for its collator.
        dataset.batch_collate_fn_cls=PortableCollate
        sampler=PortableSampler(len(dataset),seed=45)
        tracker['sampler']=sampler
        return original_loader(fabric=fabric,dataset=wrapped,batch_size=batch_size,num_workers=num_workers,
                               loader_args={**(loader_args or {}),'shuffle':False,'sampler':sampler,
                                            'generator':torch.Generator().manual_seed(45)})
    H.get_train_dataloader=loader
    original_val_loader=H.get_val_dataloader
    def val_loader(fabric,dataset,batch_size,num_workers,loader_args=None):
        return original_val_loader(fabric=fabric,dataset=dataset,batch_size=batch_size,num_workers=num_workers,
            loader_args={**(loader_args or {}),'generator':torch.Generator().manual_seed(46)})
    H.get_val_dataloader=val_loader
    # Native 0.18 restarts best_agg_metric_values=None on resume, so the first
    # validation would overwrite best.ckpt/exported_best.pt even if worse. Seed it
    # from the checkpoint so native comparison logic keeps the historical best.
    original_best=H.get_best_metrics
    def best(best_agg_metric_values,last_agg_metric_values,step,metric_args):
        if best_agg_metric_values is None and tracker.get('restored_best') is not None:
            best_agg_metric_values=tracker['restored_best'];tracker['restored_best']=None
        result=original_best(best_agg_metric_values=best_agg_metric_values,last_agg_metric_values=last_agg_metric_values,
                             step=step,metric_args=metric_args)
        tracker['best']=result
        import math
        st=best_state(result)
        st['metric_values']={k:(v if math.isfinite(v) else None) for k,v in st['metric_values'].items()}
        write(out/'best_record.json',dict(step=st['step'],optimizer_steps=st['step']+1,watch_metric=st['watch_metric'],
              value=st['watch_metric_value'],mode=st['watch_metric_mode'],metric_values=st['metric_values'],
              last_evaluated_step=step,last_value=last_agg_metric_values.watch_metric_value))
        return result
    H.get_best_metrics=best
    def opt(self,*args,**kwargs):
        import faulthandler
        faulthandler.cancel_dump_traceback_later()
        optimizer,scheduler=original_opt(self,*args,**kwargs)
        # Avoid the CUDA foreach AdamW parameter-sized temporary on an 8GB GPU.
        for group in optimizer.param_groups: group['foreach']=False
        tracker.update(model=self,optimizer=optimizer,scheduler=scheduler,micro=0,last=time.monotonic(),updates=0)
        probes={}
        for name,p in self.model.named_parameters():
            group=('backbone' if name.startswith('backbone.') else 'encoder' if name.startswith('encoder.') else
                   'class' if 'score_head' in name else 'denoise' if 'denoising_class_embed' in name else
                   'localization' if 'bbox_head' in name else 'decoder')
            if p.requires_grad and p.numel()>1 and group not in probes:probes[group]=(name,p)
        tracker['probes']=probes
        # torch restores AdamW state by (group, position), never by name; keep the
        # ordered name map in the checkpoint and compare it before every restore.
        names={id(p):n for n,p in self.named_parameters()}
        tracker['param_identity']=[[gi,pos,names[id(p)],list(p.shape)] for gi,g in enumerate(optimizer.param_groups) for pos,p in enumerate(g['params'])]
        def pre(o,a,k):
            tracker['before']={n:p.detach().float().cpu().clone() for n,(_,p) in probes.items()}
            tracker['lr_before']=[g['lr'] for g in o.param_groups]
            norms={n:float(p.grad.detach().float().norm()) if p.grad is not None else None for n,(_,p) in probes.items()}
            assert all(v is not None and v>0 and __import__('math').isfinite(v) for v in norms.values()),norms
            tracker['grad']=norms
        def post(o,a,k):
            tracker['updates']+=1
            tracker['delta']={n:float((p.detach().float().cpu()-tracker['before'][n]).abs().max()) for n,(_,p) in probes.items()}
        optimizer.register_step_pre_hook(pre);optimizer.register_step_post_hook(post)
        write(out/'optimizer_identity.json',dict(groups=[dict(name=g.get('name'),lr=g['lr'],base_lr=scheduler.base_lrs[i],parameters=sum(p.numel() for p in g['params'])) for i,g in enumerate(optimizer.param_groups)],
            model_args=self.model_args.model_dump(),scheduler=scheduler.state_dict(),probes={k:n for k,(n,p) in probes.items()},activation_checkpoint='each ConvNeXt Block, nonreentrant, preserve RNG',frozen=False))
        return optimizer,scheduler
    LTDETRObjectDetectionTrain.get_optimizer=opt
    original_step=LTDETRObjectDetectionTrain.training_step
    def step(self,fabric,batch,step):
        tracker['fabric']=fabric
        tracker['sampler'].commit(batch['r45_ordinal'])
        if smoke and tracker.get('replayed',0)<2 and int(batch['r45_ordinal'][0]) in (0,48):
            # Augmentation must depend only on (seed, ordinal), not on worker/process.
            w=tracker['wrapped'];o=int(batch['r45_ordinal'][0]);i=int(batch['r45_index'][0])
            again=PortableCollate('train',w.native.transform.transform_args)([w[(i,o)]])
            same=bool(torch.equal(again['image'],batch['image'].cpu()) and torch.equal(again['bboxes'][0],batch['bboxes'][0].cpu())
                      and torch.equal(again['classes'][0],batch['classes'][0].cpu()))
            append(out/'replay_check.jsonl',dict(ordinal=o,index=i,main_process_equals_worker=same))
            assert same,('augmentation differs between worker and main process',o)
            tracker['replayed']=tracker.get('replayed',0)+1
        assert tracker['sampler'].cursor==step*16+tracker['micro']%16+1
        assert batch['image'].shape[1:]==(3,1024,1024),batch['image'].shape
        for b,c in zip(batch['bboxes'],batch['classes']):
            assert torch.isfinite(b).all() and (b>=0).all() and (b<=1).all()
            assert ((c>=0)&(c<12)).all()
        import hashlib as hl
        def th(t):return hl.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
        tracker.setdefault('samples',[]).extend([int(o),int(i),th(im),th(b),th(c)] for o,i,im,b,c in
            zip(batch['r45_ordinal'].tolist(),batch['r45_index'].tolist(),batch['image'],batch['bboxes'],batch['classes']))
        result=original_step(self,fabric,batch,step)
        assert torch.isfinite(result.loss),('nonfinite',step)
        tracker['micro']+=1;tracker['step']=step;tracker['loss']=float(result.loss.detach())
        return result
    LTDETRObjectDetectionTrain.training_step=step
    original_end=LTDETRObjectDetectionTrain.on_train_batch_end
    def end(self):
        original_end(self)
        torch.cuda.synchronize()
        opt=tracker['optimizer'];sched=tracker['scheduler'];n=tracker['step']+1
        adam=sorted({int(s['step']) for s in opt.state.values() if 'step' in s})
        ema=self.ema_model._updates
        assert adam==[n] and ema==n and sched.last_epoch==n,(adam,ema,sched.last_epoch,n)
        assert tracker['micro'] % 16 == 0,tracker['micro']
        row=dict(step=n,microbatches_this_process=tracker['micro'],loss=tracker['loss'],adam_steps=adam,ema_updates=ema,
                 scheduler_step=sched.last_epoch,lr_used=tracker['lr_before'],lr_next=[g['lr'] for g in opt.param_groups],
                 grad_norms=tracker['grad'],probe_delta=tracker['delta'],amp='bf16-mixed, no GradScaler; nonfinite abort',
                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                 cuda_free_total_mib=[v/2**20 for v in torch.cuda.mem_get_info()],
                 consumed_samples=tracker['sampler'].cursor,samples=tracker.pop('samples'),
                 seconds_since_previous_update=time.monotonic()-tracker['last'])
        tracker['training_peak_allocated_mib']=max(tracker.get('training_peak_allocated_mib',0),row['peak_allocated_mib'])
        tracker['training_peak_reserved_mib']=max(tracker.get('training_peak_reserved_mib',0),row['peak_reserved_mib'])
        append(out/'updates.jsonl',row);tracker['last']=time.monotonic()
        # Native quadratic warmup starts at LR=0, then may be below one FP32
        # ULP for a particular probe. Require movement after its ramp, and use
        # the short warmup admission to verify every intended gradient path.
        if smoke and n>1:
            assert all(v>0 for v in tracker['delta'].values()),row
        if not smoke and n>self.model_args.lr_warmup_steps+10:
            stalled=tracker.setdefault('stalled',{k:0 for k in tracker['delta']})
            for key,value in tracker['delta'].items():stalled[key]=stalled[key]+1 if value==0 else 0
            assert max(stalled.values())<10,('ten consecutive stalled probe updates',stalled)
        # Native resume restarts at step+1, so a pause on a step that still owes the
        # native save/validate/export (or the final export) would silently skip it.
        # Pause only at a boundary with no native work pending; otherwise defer.
        total=5 if smoke else 6300
        owes_native_work=n>=total or n%(2 if smoke else 175)==0 or n%(2 if smoke else 437)==0
        request=out/'PAUSE_REQUESTED'
        after=json.loads(request.read_bytes()).get('after_step',0) if request.exists() else None
        if after is not None and n>after and not owes_native_work:
            save(fabric=tracker['fabric'],out_dir=out/'native',state=tracker['state'],best_or_last='last')
            receipt=json.loads((out/'checkpoint_receipt.json').read_bytes())
            import importlib.metadata as md
            best=tracker.get('best')
            native=out/'native'
            archive=out/'pause-archive'/f'step-{n}'
            if (native/'exported_models/exported_best.pt').exists():
                import shutil
                archive.mkdir(parents=True,exist_ok=True)
                shutil.copy2(native/'exported_models/exported_best.pt',archive/'exported_best.pt')
                shutil.copy2(out/'best_record.json',archive/'best_record.json')
            write(out/'pause_complete.json',dict(optimizer_steps=n,total_optimizer_steps=total,
                consumed_samples=tracker['sampler'].cursor,remaining_optimizer_steps=total-n,
                checkpoint='native/checkpoints/last.ckpt',checkpoint_sha256=receipt['sha256'],checkpoint_bytes=receipt['bytes'],
                best=None if best is None else dict(step=best.step,watch_metric=best.agg_metric_values.watch_metric,
                    value=best.agg_metric_values.watch_metric_value),best_archive=str(archive) if archive.exists() else None,
                source_sha256=source_hashes(),
                versions={k:md.version(k) for k in ['torch','numpy','albumentations','lightly-train']},
                resume=f'python -B research/r45/runtime.py train --size SIZE --out OUT --dataset-root DATASET --resume'))
            raise TrainingPause()
    LTDETRObjectDetectionTrain.on_train_batch_end=end
    original_save=H.save_checkpoint
    def save(*args,**kwargs):
        from research.r45.state_audit import optimizer_fingerprint
        state=kwargs['state'];p=H.get_checkpoint_path(kwargs['out_dir'],kwargs['best_or_last'])
        import random
        import numpy as np
        progress=tracker['sampler'].state_dict()
        assert progress['cursor']==(state['step']+1)*16
        portable={k:v for k,v in state.items() if k!='train_dataloader'}
        portable['r45']={'schema':'mmd-r45-portable-v1','sampler':progress,
            'recipe_sha256':digest(ROOT/'research/r45/protocol.json'),
            'annotation_sha256':json.loads((out/'data_identity.json').read_bytes())['source_annotation_sha256'],
            'total_optimizer_steps':5 if smoke else 6300,
            'param_identity':tracker['param_identity'],
            'best':None if tracker.get('best') is None else best_state(tracker['best']),
            'sources':source_hashes(),
            'rng':dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())}
        before=optimizer_fingerprint(state['optimizer'].state_dict())
        result=original_save(*args,**{**kwargs,'state':portable})
        disk=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
        after=optimizer_fingerprint(disk['optimizer'])
        assert before==after,'AdamW state changed during serialization'
        assert 'train_dataloader' not in disk
        write(out/(kwargs['best_or_last']+'-optimizer-audit.json'),dict(before=before,serialized=after,exact=True))
        # Small export-clock sidecar; all resumable RNG/progress also lives IN
        # the self-contained checkpoint, so migration does not require sidecars.
        rng=p.with_suffix('.r45-rng.pt');tmp=rng.with_suffix('.tmp')
        torch.save(dict(step=state['step']),tmp);tmp.replace(rng)
        write(out/'checkpoint_receipt.json',dict(path=str(p),step=state['step'],bytes=p.stat().st_size,sha256=digest(p),
            format='mmd-r45-portable-v1',sampler=progress,optimizer_exact_roundtrip=True,sources=portable['r45']['sources']))
        return result
    H.save_checkpoint=save
    def resume(*args,**kwargs):
        import random
        import numpy as np
        from research.r45.state_audit import optimizer_fingerprint
        state=kwargs['state'];fabric=kwargs['fabric'];path=kwargs['checkpoint_path']
        disk=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        meta=disk['r45'];assert meta['schema']=='mmd-r45-portable-v1'
        assert meta['recipe_sha256']==digest(ROOT/'research/r45/protocol.json')
        assert meta['annotation_sha256']==json.loads((out/'data_identity.json').read_bytes())['source_annotation_sha256']
        assert meta['total_optimizer_steps']==(5 if smoke else 6300)
        expected=optimizer_fingerprint(disk['optimizer'])
        # torch restores AdamW state by (group, position). Names must match in order,
        # and each saved moment shape must match the parameter at that position.
        assert meta['param_identity']==tracker['param_identity'],'optimizer parameter name/group/position map differs'
        shapes={(g,p):sh for g,p,_,sh in meta['param_identity']}
        for r in expected['parameter_states']:
            assert list(r['moments']['exp_avg']['shape'])==shapes[(r['group_index'],r['position_in_group'])],r['checkpoint_param_id']
        tracker['restored_best']=tracker['best']=None if meta['best'] is None else best_from_state(meta['best'])
        load_state={k:v for k,v in state.items() if k!='train_dataloader'}
        with H._torch_weights_only_false():fabric.load(path=path,state=load_state)
        state.update(load_state)
        actual=optimizer_fingerprint(state['optimizer'].state_dict())
        assert actual==expected,'AdamW state changed on restore'
        tracker['sampler'].load_state_dict(meta['sampler'])
        assert tracker['sampler'].cursor==(state['step']+1)*16
        rng=meta['rng']
        random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state_all(rng['cuda'])
        write(out/'restore_receipt.json',dict(step=state['step'],path=str(kwargs['checkpoint_path']),checkpoint_sha256=digest(path),
            rng_restored=True,sampler=meta['sampler'],optimizer_exact=True,optimizer_fingerprint=actual,
            loader_note='committed ordinal restored; prefetched unconsumed samples regenerated deterministically',
            param_identity_checked=len(meta['param_identity']),best_restored=meta['best'] and dict(step=meta['best']['step'],value=meta['best']['watch_metric_value']),
            checkpoint_sources=meta['sources'],resume_sources=source_hashes(),scheduler=state['scheduler'].state_dict()))
        tracker['state']=state
    H.resume_from_checkpoint=resume
    original_finetune=H.finetune_from_checkpoint
    def finetune(*args,**kwargs):
        result=original_finetune(*args,**kwargs);tracker['state']=kwargs['state'];return result
    H.finetune_from_checkpoint=finetune
    return tracker

class TrainingPause(Exception):pass

def train(a):
    import torch
    import lightly_train
    assert (os.name=='nt' or sys.platform.startswith('linux')) and torch.cuda.is_available()
    assert lightly_train.__version__=='0.18.0',lightly_train.__version__
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    a.out.mkdir(parents=True,exist_ok=True)
    alias=f'dinov3/convnext-{a.size}-ltdetr-coco'
    from lightly_train._task_models.ltdetr_object_detection.config import LTDETR_MODEL_REGISTRY
    spec=LTDETR_MODEL_REGISTRY.get_alias_metadata(alias).downloadable_checkpoint
    weights=Path(os.environ['LIGHTLY_TRAIN_MODEL_CACHE_DIR'])/spec.url
    if not weights.exists():
        raise FileNotFoundError('User supplies pretrained detector; automatic downloading disabled: '+str(weights))
    assert digest(weights)==HASHES[a.size],('pretrained hash',weights)
    write(a.out/'pretrained.json',dict(alias=alias,path=str(weights),sha256=digest(weights),bytes=weights.stat().st_size,
        source_commit='0d0ec65bea3ef952ae51f93440d9986333dc5b79'))
    dataset=data(a.out,a.smoke,a.dataset_root)
    telemetry=install_hooks(a.out,a.smoke)
    steps=5 if a.smoke else 6300
    accum=16
    # 6300 successful optimizer steps = 100800 source presentations =72 natural
    # Train1400 epochs. Native infinite loader crosses epoch boundaries.
    model_args=dict(lr=5e-4,backbone_lr_factor=.05,lr_warmup_steps=1 if a.smoke else 262,
        scheduler_flat_steps=1 if a.smoke else 3150,scheduler_no_aug_steps=1 if a.smoke else 700,
        ema_warmup_steps=2000,use_ema_model=True)
    trans=dict(image_size=[1024,1024],val=dict(image_size=[1024,1024]),
               scale_jitter=None,mixup=None,copyblend=None,mosaic=None,min_bbox_size_px=1.)
    if a.smoke:
        for k in ['photometric_distort','random_zoom_out','random_iou_crop']:
            trans[k]=dict(step_start=0,step_stop=None)
    kwargs=dict(out=str(a.out/'native'),data=dataset,model=alias,steps=steps,batch_size=1,num_workers=2,
        gradient_accumulation_steps=accum,precision='bf16-mixed',devices=1,accelerator='cuda',seed=45,
        model_args=model_args,transform_args=trans,resume_interrupted=a.resume,
        logger_args=dict(log_every_num_steps=1 if a.smoke else 25,val_every_num_steps=2 if a.smoke else 437,
                         tensorboard=None),metric_args=dict(classwise=True),
        save_checkpoint_args=dict(save_every_num_steps=2 if a.smoke else 175,save_last=True,save_best=True))
    if not a.resume:write(a.out/'request.json',kwargs)
    else:
        old=json.loads((a.out/'request.json').read_bytes())
        # Physical paths relocate across systems; algorithm and training clocks
        # remain frozen. COCO content hashes are checked independently.
        ignored={'out','data','resume_interrupted'}
        assert {k:v for k,v in old.items() if k not in ignored}=={k:v for k,v in kwargs.items() if k not in ignored}
        write(a.out/'resume_request.json',kwargs)
        stamp=time.time_ns()
        for name in ['PAUSE_REQUESTED','pause_complete.json']:
            marker=a.out/name
            if marker.exists():marker.rename(a.out/(name+'.before-resume-'+str(stamp)))
    try:lightly_train.train_object_detection(**kwargs)
    except TrainingPause:sys.exit(75)
    write(a.out/'train_complete.json',dict(steps=steps,peak_allocated_mib=telemetry['training_peak_allocated_mib'],
        peak_reserved_mib=telemetry['training_peak_reserved_mib'],
        final_validation_phase_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,source_sha256=digest(__file__)))

def export(a):
    import torch
    import numpy as np
    from PIL import Image
    from lightly_train._task_models.task_model_helpers import load_model
    from r7_rtdetr import candidate_box
    torch.set_num_threads(2)
    model=load_model(str(a.checkpoint),device='cuda').eval()
    source=ROOT/'runs/data/mmd-r11-coco'
    from r11_deim import prepared
    m=prepared(source);docs=json.loads((source/'val.json').read_bytes())
    images=Path(a.dataset_root or os.environ.get('MMD_R45_DATASET_ROOT',m['dataset']))/'visible'
    assert list(model.classes.values())==CLASSES
    # Exported metadata is fixed1024; explicit preprocessing equals native RGB
    # square resize/ImageNet normalize, raw logits bypass default flattened Top-K.
    norm=model.image_normalize
    mean=torch.tensor(norm['mean'],device='cuda')[:,None,None];std=torch.tensor(norm['std'],device='cuda')[:,None,None]
    values={};dims={}
    count=4 if a.smoke else 600
    with torch.inference_mode():
        for im in docs['images'][:count]:
            p=images/im['file_name'];stem=p.stem
            # Native validation resize uses OpenCV bilinear, use identical path.
            import cv2
            arr=np.asarray(Image.open(p).convert('RGB'))
            arr=cv2.resize(arr,(1024,1024),interpolation=cv2.INTER_LINEAR)
            x=torch.from_numpy(arr.copy()).to('cuda').permute(2,0,1).float()/255
            raw=model(((x-mean)/std)[None])
            boxes=raw.boxes[0].float().cpu();scores=raw.logits[0].sigmoid().float().cpu()
            assert boxes.shape==(300,4) and scores.shape==(300,12),(boxes.shape,scores.shape)
            rows=[]
            for b,ss in zip(boxes.tolist(),scores.tolist()):
                cx,cy,w,h=b
                for c,score in enumerate(ss):
                    row=candidate_box(c,(cx-w/2,cy-h/2,cx+w/2,cy+h/2),score)
                    if row is not None:rows.append([row.category,*row.xywh,row.confidence])
            values[stem]=rows;dims[stem]=[im['width'],im['height']]
    a.out.mkdir(parents=True,exist_ok=True)
    p=a.out/'candidates.json.gz'
    with gzip.open(p,'wt',encoding='utf-8') as f:json.dump(values,f,allow_nan=False)
    best='best' in a.checkpoint.stem
    # The small sidecar binds the corresponding native saved checkpoint clock.
    clock_path=a.checkpoint.parent.parent/'checkpoints'/('best.r45-rng.pt' if best else 'last.r45-rng.pt')
    clock=torch.load(clock_path,map_location='cpu',weights_only=False)
    n=clock['step']+1
    write(a.out/'report.json',dict(split='H600' if not a.smoke else 'H600-admission4',images=count,image_stems=list(values),
        training_images=1400,raw_pairs_per_image=3600,emitted_rows={s:len(r) for s,r in values.items()},checkpoint_step=n,total_optimizer_steps=5 if a.smoke else 6300,
        checkpoint_epoch=n*16/1400,checkpoint_selection='h600-selected-best' if best else 'fixed-final72',
        classes=CLASSES,candidate_sha256=digest(p),checkpoint_sha256=digest(a.checkpoint),identity='R45-'+str(a.checkpoint),
        checkpoint_path=str(a.checkpoint),h600_training_overlap=False,historical_h600_selection_bias=True,dimensions=dims,
        candidate_contract=dict(input_size=[1024,1024],normalization=norm,weights='native exported EMA',precision='FP32',
            color='RGB',topk=None,queries=300,classes_per_query=12,nms=False,threshold=0.,coordinates='clipped-original-normalized-cxcywh'),
        row_format=['class','cx','cy','w','h','confidence']))

if __name__=='__main__':
    os.environ['LIGHTLY_TRAIN_EVENTS_DISABLED']='1'
    os.environ['NO_ALBUMENTATIONS_UPDATE']='1'
    import faulthandler
    faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=False)
    import socket
    socket.setdefaulttimeout(45)
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','export','pause']);p.add_argument('--size',choices=HASHES,default='large')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--dataset-root',type=Path)
    a=p.parse_args();os.chdir(ROOT)
    if a.mode=='pause':write(a.out/'PAUSE_REQUESTED',{'requested':True});print('Pause requested at next successful optimizer boundary')
    elif a.mode=='train':train(a)
    else:export(a)
