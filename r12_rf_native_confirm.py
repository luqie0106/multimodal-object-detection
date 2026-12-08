"""Fixed Final/Best EMA native-AMP H600 export and unified scoring."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from e05_competition_eval import CLASSES, read_labels, score_competition
from postproc_eval import submit
from r4b_collect_candidates import digest, save_candidates
from r11_candidate_eval import _read_rows
from r12_rf_parity_evidence import cpu, plain, callback_targets, compare_evaluators, pixel_predictions
from r12_rf_export_recovery import convert_detections
from r12_rf_parity_audit import RUN, coverage


def write(path,value):
    Path(path).write_text(json.dumps(plain(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def collect(a):
    import torch
    import r12_rfdetr as rf
    from rfdetr import RFDETR
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule
    from hashlib import sha256
    evidence=json.loads((a.six/'audit.json').read_bytes())
    if not evidence['evaluator_parity_passed'] or len(evidence['records'])!=6:
        raise ValueError('Six-image CPU closure missing')
    if not all(r['default_vs_saved']['exact'] for r in evidence['records']):
        raise ValueError('predict does not reproduce original cache')
    for n,h in evidence['artifact_sha256'].items():
        if digest(a.six/n)!=h:raise ValueError('Six-image evidence changed: '+n)
    rf.environment()
    complete=rf.inspect_checkpoint(SimpleNamespace(name=RUN,profile='M-1024-b2-a8'),complete=True)
    if complete['checkpoint_sha256']!=evidence['checkpoint_sha256']:
        raise ValueError('Final checkpoint changed')
    run=rf.ROOT/'runs/rgbdt'/RUN
    saved=torch.load(run/'last.ckpt',map_location='cpu',weights_only=False)
    checkpoint=run/('last.ckpt' if a.weights=='final' else 'checkpoint_best_ema.pth')
    if a.weights=='best':
        if digest(checkpoint)!='2e08b764db2ff02d457aafa940b3488e16239453910b822a80656df9387c0331':
            raise ValueError('Best EMA checkpoint identity changed')
        selected=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if int(selected['epoch'])!=49:raise ValueError('Best EMA must be epoch50')
        state=selected['model']
    else:
        selected=saved
        ema=next(v['average_model_state_dict'] for v in saved['callbacks'].values() if 'average_model_state_dict' in v)
        state={k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')}
    model=RFDETR.from_checkpoint(checkpoint,trust_checkpoint=True,device='cuda')
    model.model.model.load_state_dict(state,strict=True)
    state_hash=sha256()
    for k,v in model.model.model.state_dict().items():
        if not torch.equal(v.cpu(),state[k].to(dtype=v.dtype).cpu()):raise ValueError('EMA mismatch: '+k)
        state_hash.update(k.encode());state_hash.update(v.detach().cpu().contiguous().numpy().tobytes())
    if a.weights=='final' and state_hash.hexdigest()!=evidence['ema_identity']['loaded_state_sha256']:raise ValueError('Six-image EMA identity changed')
    actual_config=model.model_config.model_dump(mode='json')
    if {k:v for k,v in actual_config.items() if k!='pretrain_weights'}!={k:v for k,v in evidence['model_config'].items() if k!='pretrain_weights'}:
        raise ValueError('Validated native model configuration changed')
    ema_identity={'checkpoint_epoch_raw':int(selected['epoch']),'completed_epochs':int(selected['epoch'])+1,
                  'all_state_tensors_equal':True,'tensors':len(state),'loaded_state_sha256':state_hash.hexdigest(),
                  'source':'model (official Best EMA)' if a.weights=='best' else 'callbacks.average_model_state_dict.module.model'}
    if list(model.class_names)!=list(CLASSES):raise ValueError('Class order differs')
    model.model.model.to('cuda').eval()
    config=json.loads((run/'r12_config.json').read_bytes())
    tc=TrainConfig(**{**config['train'],'dataset_dir':str(rf.DATA),'num_workers':0,'eval_batch_size':1})
    if tc.model_dump(mode='json')!=evidence['train_config']:raise ValueError('Six-image loader/evaluator configuration changed')
    data=RFDETRDataModule(model.model_config,tc);data.setup('validate');loader=data.val_dataloader()
    annotation=json.loads((rf.DATA/'valid/_annotations.coco.json').read_bytes());images={x['id']:x for x in annotation['images']}
    reuse={r['stem']:r for r in evidence['records']} if a.weights=='final' else {}
    prior=_read_rows(a.six/'native_amp.json.gz') if reuse else {}
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);(a.output/'images').mkdir()
    values={};dimensions={};records=[];forward_count=0
    with torch.inference_mode():
        for samples,targets in loader:
            targets=list(targets);target=targets[0];image_id=int(target['image_id'].item())
            image=images[image_id];stem=Path(image['file_name']).stem;w,h=image['width'],image['height']
            gt=callback_targets(targets,tc,loader.dataset)
            if stem in reuse:
                previous_gt=torch.load(a.six/f'{stem}-gt.pt',map_location='cpu',weights_only=False)
                if plain(previous_gt['loader_targets'])!=plain(cpu(targets)) or plain(previous_gt['callback_targets'])!=plain(gt):
                    raise ValueError('Reused GT differs: '+stem)
                raw=torch.load(a.six/f'{stem}-native_amp-raw.pt',map_location='cpu',weights_only=False)[-1]
                post=torch.load(a.six/f'{stem}-native_amp-post.pt',map_location='cpu',weights_only=False)
                boxes=prior[stem];origin='reused-six-image-native-amp'
            else:
                sizes=torch.stack([t['orig_size'] for t in targets]).to('cuda')
                with torch.autocast('cuda',dtype=torch.float16):
                    raw_gpu=model.model.model(samples.to('cuda'))
                    post=model.model.postprocess(raw_gpu,sizes)[0]
                raw=cpu({k:v for k,v in raw_gpu.items() if k in ('pred_logits','pred_boxes')});post=cpu(post)
                detections=SimpleNamespace(xyxy=post['boxes'].float().numpy(),confidence=post['scores'].float().numpy(),class_id=post['labels'].numpy())
                boxes=convert_detections(detections,w,h);origin='new-native-amp';forward_count+=1
            torch.save({'raw':raw,'post':post,'loader_targets':cpu(targets),'callback_targets':gt,
                        'image_id':image_id,'orig_size':[h,w],'origin':origin},a.output/'images'/f'{stem}.pt')
            values[stem]=boxes;dimensions[stem]=[w,h];records.append({'stem':stem,'image_id':image_id,'origin':origin})
            if len(records)%100==0:print(f'Native H600 {len(records)}/600; new forwards={forward_count}',flush=True)
    manifest=json.loads((rf.DATA/'manifest.json').read_bytes())
    if set(values)!=set(manifest['stems']['val']) or len(values)!=600 or forward_count!=600-len(reuse):
        raise ValueError('H600 coverage or six-image reuse differs')
    save_candidates(a.output/'candidates.json.gz',values)
    report={'protocol':'mmd-r12-rf-native-confirm-v1','candidate_family':'rf','scope':'holdout','preview':False,
            'images':600,'image_stems':list(values),'dimensions':dimensions,'classes':list(CLASSES),'training_images':1400,
            'checkpoint_sha256':digest(checkpoint),'final_checkpoint_sha256':complete['checkpoint_sha256'],
            'ema_identity':ema_identity,'identity':saved['r12_identity'],'complete':complete,
            'candidate_sha256':digest(a.output/'candidates.json.gz'),'data_manifest_sha256':digest(rf.DATA/'manifest.json'),
            'inference':{'weights':'best epoch50 EMA' if a.weights=='best' else 'final epoch100 EMA','precision':'native autocast FP16','threshold':0.,'max_rows':300,'nms':False,
                         'loader':'official validation aspect-preserving PIL resize/normalize/padded NestedTensor','geometry':'official clamp; reserved/zero-area filter'},
            'model_config':actual_config,'train_config':tc.model_dump(mode='json'),'records':records,
            'new_cuda_images':forward_count,'reused_images':list(reuse),'six_image_audit_sha256':digest(a.six/'audit.json'),
            'source_sha256':{n:digest(Path(n)) for n in ('r12_rf_native_confirm.py','r12_rf_parity_evidence.py','r12_rf_parity_audit.py')},
            'selection':('Best EMA selected on H600 native mAP; H600 checkpoint selection bias; no training overlap' if a.weights=='best'
                         else 'Fixed final epoch100; H600 excluded from fitting; historical experiment selection bias'),
            'checkpoint_selection_bias':a.weights=='best'}
    write(a.output/'report.json',report)


def score(a):
    import torch
    import r12_rfdetr as rf
    report=json.loads((a.output/'report.json').read_bytes())
    if digest(a.output/'candidates.json.gz')!=report['candidate_sha256']:raise ValueError('Candidates changed')
    bank=_read_rows(a.output/'candidates.json.gz');posts=[];targets=[];converted=[];truth={}
    for row in report['records']:
        stem=row['stem'];item=torch.load(a.output/'images'/f'{stem}.pt',map_location='cpu',weights_only=False)
        h,w=item['orig_size'];posts.append(item['post']);targets.append(item['callback_targets'][0])
        converted.append(pixel_predictions(bank[stem],w,h))
        truth[stem]=read_labels(rf.ROOT/'datasets/Train2000/labels'/f'{stem}.txt')[0]
    tc=report['train_config'];native=compare_evaluators(posts,targets,tc['eval_backend'],tc['eval_max_dets'])
    converted_native=compare_evaluators(converted,targets,tc['eval_backend'],tc['eval_max_dets'])
    import csv
    epoch=report['ema_identity']['checkpoint_epoch_raw']
    history_path=rf.ROOT/'runs/rgbdt'/RUN/'metrics.csv'
    historical=next(r for r in csv.DictReader(history_path.open()) if r['epoch']==str(epoch) and r['val/ema_mAP_50_95'])
    history={k:float(historical[v]) for k,v in [('map','val/ema_mAP_50_95'),('map_50','val/ema_mAP_50'),('map_75','val/ema_mAP_75')]}
    delta={k:native['native'][k]-v for k,v in history.items()}
    competition=score_competition(truth,{s:submit(v,0) for s,v in bank.items()})
    competition.update(AP90=competition['by_iou']['0.90'],AP95=competition['by_iou']['0.95'])
    result={'protocol':'mmd-r12-rf-native-confirm-dual-score-v1','images':len(bank),'checkpoint_sha256':report['checkpoint_sha256'],
            'candidate_sha256':report['candidate_sha256'],'native_full_post':native,'native_same_candidates':converted_native,
            'competition':competition,'coverage':coverage(truth,bank),
            'historical_native':{'epoch':epoch+1,'metrics_csv_sha256':digest(history_path),'metrics':history,'delta':delta,'exact':all(v==0 for v in delta.values())},
            'checkpoint_selection_bias':report.get('checkpoint_selection_bias',False),
            'competition_contract':'original YOLO GT; conf>.001/global top100; strict recall; fixed 12-class macro',
            'new_cuda_images':report['new_cuda_images'],'reused_images':report['reused_images'],
            'native_conversion_map_delta':converted_native['native']['map']-native['native']['map'],
            'evaluator_parity_passed':native['passed'] and converted_native['passed']}
    write(a.output/'dual-score.json',result)
    if not result['evaluator_parity_passed']:raise ValueError('Native evaluator disagreement; see dual-score.json')
    print(json.dumps({'images':600,'native_map':native['native']['map'],'competition_map':result['competition']['mAP50-95']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('collect','score'))
    p.add_argument('--six',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--weights',choices=('final','best'),default='final')
    a=p.parse_args();globals()[a.mode](a)
