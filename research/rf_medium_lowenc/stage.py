"""Authorized Linux RF Medium stages, run by the existing serial systemd queue."""
import argparse
import hashlib
import importlib.metadata as metadata
import inspect
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('MMD_PROJECT_ROOT', '/home/luqie/projects/mmd'))
sys.path.insert(0, str(ROOT))
from runtime import Evidence, counters, install, write
import torch


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def construct(recipe, output, device='cpu'):
    from rfdetr.config import RFDETRMediumConfig, TrainConfig
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule
    from pytorch_lightning import seed_everything
    from e05_competition_eval import CLASSES
    if metadata.version('rfdetr')!='1.12.1' or metadata.version('pytorch-lightning')!='2.6.6':
        raise RuntimeError('This experiment requires RF-DETR 1.12.1 / Lightning 2.6.6')
    seed_everything(recipe['train']['seed'], workers=True)
    weight = ROOT/recipe['initialization']['path']
    if hashlib.md5(weight.read_bytes()).hexdigest() != recipe['initialization']['md5']:
        raise RuntimeError('Official COCO initialization mismatch')
    mc = RFDETRMediumConfig(num_classes=12, resolution=1024, gradient_checkpointing=True,
                           pretrain_weights=str(weight), device=device)
    tc = TrainConfig(**recipe['train'], epochs=100, dataset_dir=str(ROOT/'runs/data/mmd-r12-rf'),
                     output_dir=str(output), batch_size=2, grad_accum_steps=8, class_names=list(CLASSES))
    module = RFDETRModelModule(mc, tc)
    data = RFDETRDataModule(mc, tc)
    return mc, tc, module, data


def cpu(a, recipe):
    from rfdetr.training.param_groups import get_param_dict
    from rfdetr._namespace import _namespace_from_configs
    from e05_competition_eval import CLASSES
    torch.set_num_threads(1)
    mc, tc, module, data = construct(recipe, a.run/'cpu')
    data.setup('fit')
    manifest=read(ROOT/'runs/data/mmd-r12-rf/manifest.json')
    if list(data.class_names) != list(CLASSES) or module.model.class_embed.out_features != 13:
        raise RuntimeError('Class order/head contract differs')
    for split, key, count in [('train','train',1400),('valid','val',600)]:
        ann=ROOT/f'runs/data/mmd-r12-rf/{split}/_annotations.coco.json'
        doc=read(ann)
        ids={Path(v['file_name']).stem for v in doc['images']}
        if ids != set(manifest['stems'][key]) or len(ids)!=count:
            raise RuntimeError('Frozen split identity mismatch')
        if sha(ann) != {k.replace(chr(92),'/'):v for k,v in manifest['annotations'].items()}[f'{split}/_annotations.coco.json']:
            raise RuntimeError('Frozen annotations changed')
    # Check real loading coverage against official initialization after upstream
    # head replacement and positional interpolation; do not require unchanged PE.
    ck=torch.load(ROOT/recipe['initialization']['path'],map_location='cpu',weights_only=False)['model']
    actual=module.model.state_dict(); matched=0; changed=[]
    for k,v in ck.items():
        if k in actual and actual[k].shape==v.shape:
            if not torch.equal(actual[k],v): changed.append(k)
            else: matched+=v.numel()
    if changed or matched < .9*sum(v.numel() for v in actual.values() if isinstance(v,torch.Tensor)):
        raise RuntimeError(f'Initialization coverage invalid: {changed[:8]}')
    groups=get_param_dict(_namespace_from_configs(mc,tc),module.model)
    names={id(p):n for n,p in module.model.named_parameters()}
    records=[]
    for g in groups:
        params=[g['params']] if isinstance(g['params'],torch.Tensor) else list(g['params'])
        records.append(dict(initial_lr=g.get('lr',tc.lr), weight_decay=g.get('weight_decay',tc.weight_decay),
                            sample_names=[names[id(x)] for x in params][:2],parameters=sum(x.numel() for x in params)))
    train=data.train_dataloader(); samples,targets=next(iter(data.val_dataloader()))
    if len(data._dataset_train)!=1400 or len(train)!=704:
        raise RuntimeError('Expected unique Train1400 and padded 704 microbatches')
    source={}
    from rfdetr.training import module_model,module_data,trainer
    from rfdetr.training.callbacks import ema
    for m in (module_model,module_data,trainer,ema):
        p=Path(inspect.getfile(m));source[m.__name__]=dict(path=str(p),sha256=sha(p))
    versions={n:metadata.version(n) for n in ('rfdetr','pytorch-lightning','torch','torchvision','transformers','numpy','faster-coco-eval','torchmetrics')}
    if versions['rfdetr']!='1.12.1' or versions['pytorch-lightning']!='2.6.6':
        raise RuntimeError('Pinned package versions differ')
    if torch.cuda.is_initialized(): raise RuntimeError('CPU preparation initialized CUDA')
    write(a.run/'cpu_admission.json',dict(passed=True,versions=versions,source=source,python=sys.executable,
          initialization_sha256=sha(ROOT/recipe['initialization']['path']),matched_pretrained_elements=matched,
          train_images=1400,validation_images=600,microbatches=704,boundaries_per_epoch=88,total_boundaries=8800,
          parameter_groups=records,native_val_shape=list(samples.tensors.shape),mask_shape=list(samples.mask.shape),
          original_sizes=[t['orig_size'].tolist() for t in targets],cuda_initialized=False,forward='NOT RUN',gpu_admission='QUEUED'))
    write(a.run/'effective_config.json',dict(recipe=recipe,model=mc.model_dump(mode='json'),train=tc.model_dump(mode='json')))


def fit(a, recipe, run, admission=False, restored=None):
    from rfdetr.training import build_trainer
    run.mkdir(parents=True,exist_ok=True)
    mc,tc,module,data=construct(recipe,run,'cuda')
    callback=Evidence(run,recipe,admission,restored)
    trainer=build_trainer(tc,mc,accelerator='gpu',devices=1,extra_callbacks=[callback],num_sanity_val_steps=0)
    install(trainer)
    trainer.fit(module,data,ckpt_path=str(restored) if restored else None)
    return trainer, module


def admission(a, recipe):
    out=a.run/'admission'
    if (out/'passed.json').exists(): return
    if (out/'last.ckpt').exists():
        # A failed admission remains evidence; never reuse it as formal init.
        raise RuntimeError('Incomplete admission exists; inspect failure before retry')
    t,m=fit(a,recipe,out,True)
    c=read(out/'controlled_skip.json')
    if not c['passed']: raise RuntimeError('Controlled AMP skip did not pass')
    before=read(out/'progress.json')
    del t,m
    import gc
    gc.collect();torch.cuda.empty_cache()
    restore=out/'restored'
    t,m=fit(a,recipe,restore,True,out/'last.ckpt')
    after=read(restore/'progress.json')
    if after['successful_optimizer_updates']<=before['successful_optimizer_updates']:
        raise RuntimeError('Restored optimizer did not advance')
    del t,m;gc.collect();torch.cuda.empty_cache()
    export(a,recipe,restore/'last.ckpt',out/'export',limit=4)
    write(out/'passed.json',dict(passed=True,controlled_skip=c,restore=read(restore/'restore.json'),
                               native_ema_export_score=read(out/'export/score.json'),formal_initialization='fresh official COCO'))


def export(a, recipe, checkpoint, out, limit=0):
    if (out/'score.json').exists(): return
    from r12_rf_export_recovery import convert_detections
    from r4b_collect_candidates import save_candidates
    from types import SimpleNamespace
    from r9_cpu.d2_rt_duplicates_lib import nms
    import r38_r39_evaluate as E
    from e05_competition_eval import top_predictions
    from rfdetr.config import RFDETRMediumConfig,TrainConfig
    from rfdetr.training import RFDETRModelModule,RFDETRDataModule
    conf=read(a.run/'effective_config.json')
    mc=RFDETRMediumConfig(**{**conf['model'],'device':'cuda'})
    tc=TrainConfig(**conf['train'])
    # Build without fetching/initializing another pretrained encoder; every
    # detector tensor is immediately replaced by the selected continuous EMA.
    mc.pretrain_weights=None
    module=RFDETRModelModule(mc,tc,load_encoder_weights=False)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck.get('rf_recipe')!=recipe: raise RuntimeError('Export checkpoint belongs to another experiment')
    if not limit and int(ck['epoch'])+1!=int(a.stage[6:]):
        raise RuntimeError('Export checkpoint epoch differs from the predeclared endpoint')
    ema=next(v['average_model_state_dict'] for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
    state={k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')}
    module.model.load_state_dict(state,strict=True);module.model.cuda().eval()
    data=RFDETRDataModule(mc,tc);data.setup('validate')
    doc=read(ROOT/'runs/data/mmd-r12-rf/valid/_annotations.coco.json')
    images={x['id']:x for x in doc['images']};values={};shape=[];coco_rows=[];image_ids=[]
    with torch.inference_mode():
        for samples,targets in data.val_dataloader():
            image=images[int(targets[0]['image_id'])];stem=Path(image['file_name']).stem
            sizes=torch.stack([t['orig_size'] for t in targets]).cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                raw=module.model(samples.to('cuda'));post=module.postprocess(raw,sizes)[0]
            values[stem]=convert_detections(SimpleNamespace(xyxy=post['boxes'].float().cpu().numpy(),
                confidence=post['scores'].float().cpu().numpy(),class_id=post['labels'].cpu().numpy()),image['width'],image['height'])
            image_ids.append(image['id'])
            for box,score,label in zip(post['boxes'].cpu().tolist(),post['scores'].cpu().tolist(),post['labels'].cpu().tolist()):
                if label<12:
                    x1,y1,x2,y2=box
                    coco_rows.append(dict(image_id=image['id'],category_id=label,bbox=[x1,y1,x2-x1,y2-y1],score=score))
            if len(shape)<4: shape.append(dict(stem=stem,shape=list(samples.tensors.shape),mask_shape=list(samples.mask.shape),orig_size=sizes.cpu().tolist()))
            if limit and len(values)>=limit: break
    if not limit and set(values)!=set(read(ROOT/'runs/data/mmd-r12-rf/manifest.json')['stems']['val']):
        raise RuntimeError('Full H600 export incomplete')
    out.mkdir(parents=True,exist_ok=True);save_candidates(out/'candidates.json.gz',values)
    spec=read(ROOT/'mmd_r38_r39_v16.json')
    # Read frozen H600 truth through the existing trusted asset reader.
    allstems=read(ROOT/'runs/data/mmd-r12-rf/manifest.json')['stems']['val']
    truth,_=E.truth_inputs(ROOT,spec,allstems)
    truth={s:truth[s] for s in values}
    pred={s:top_predictions(nms([b for b in rows if b.confidence>.001],.7)) for s,rows in values.items()}
    save_candidates(out/'nms70_top100.json.gz',pred)
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt=COCO(str(ROOT/'runs/data/mmd-r12-rf/valid/_annotations.coco.json'))
    dt=gt.loadRes(coco_rows);ev=COCOeval(gt,dt,'bbox');ev.params.imgIds=image_ids
    ev.evaluate();ev.accumulate();ev.summarize()
    native={k:float(ev.stats[i]) for i,k in enumerate(('AP','AP50','AP75','APsmall','APmedium','APlarge'))}
    write(out/'score.json',dict(status='scored',images=len(values),full_h600=not limit,
          metrics=E.metrics(truth,pred),native_coco=native,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
          completed_epoch=int(ck['epoch'])+1,counts=ck['rf_counts'],native_inputs=shape,
          inference='native aspect ratio, padding mask, orig_size postprocess, FP16 continuous EMA, raw top300',
          protocol='conf>.001 class NMS .7 global Top100; frozen competition scorer',test1000_read=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['cpu','admission','train','export100','export50','record'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();recipe=read(HERE/'recipe.json');a.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    if a.stage=='cpu': return cpu(a,recipe)
    if a.stage=='admission': return admission(a,recipe)
    formal=a.run/'formal100'
    if a.stage=='train':
        if not (a.run/'admission/passed.json').exists(): raise RuntimeError('GPU admission required')
        if (formal/'complete.json').exists(): return
        resume=formal/'last.ckpt' if a.resume and (formal/'last.ckpt').exists() else None
        if formal.exists() and not resume: raise RuntimeError('Formal directory exists without resumable Last')
        trainer,module=fit(a,recipe,formal,restored=resume)
        if trainer.current_epoch<100: raise SystemExit(75)
        ck=torch.load(formal/'last.ckpt',map_location='cpu',weights_only=False)
        if int(ck['epoch'])!=99 or ck['rf_counts']['accumulation_boundaries']!=8800:
            raise RuntimeError('Formal Final100 training budget incomplete')
        write(formal/'complete.json',dict(status='complete',counts=ck['rf_counts'],checkpoint=str(formal/'last.ckpt')))
    elif a.stage.startswith('export'):
        epoch=int(a.stage[6:]); checkpoint=formal/('last.ckpt' if epoch==100 else 'checkpoint_49.ckpt')
        export(a,recipe,checkpoint,a.run/f'epoch{epoch}')
    else:
        write(a.run/'complete.json',dict(status='complete',experiment=recipe['id'],
              active_changes=['encoder LR 1.5e-4 to 5e-5','EMA successful-update semantics'],
              single100=read(a.run/'epoch100/score.json'),single50=read(a.run/'epoch50/score.json'),
              fixed_pool=read(a.run/'fixed_pool/complete.json'),
              causal_limit='Not a strict one-variable control; hardware/dependency differences also disclosed',
              fixed_final=True,best_diagnostic_only=True,test1000_read=False,upload=False))


if __name__=='__main__': main()
