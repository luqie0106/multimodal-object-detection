"""CPU evidence replay for the fixed RF parity experiment; no model forward."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from e05_competition_eval import Box, CLASSES, read_labels, score_competition
from postproc_eval import submit
from r4b_collect_candidates import digest


def cpu(value):
    import torch
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k:cpu(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [cpu(v) for v in value]
    return value


def plain(value):
    import torch
    if isinstance(value, torch.Tensor): return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [plain(v) for v in value]
    return value


def input_record(value):
    import torch
    tensor=value.tensors if hasattr(value,'tensors') else value
    mask=getattr(value,'mask',None)
    return {'tensor':cpu(tensor),'dtype':str(tensor.dtype),'mask':cpu(mask),
            'mask_dtype':str(mask.dtype) if mask is not None else None,
            'no_padding':getattr(value,'no_padding',None),'type':type(value).__name__,
            'autocast_enabled':torch.is_autocast_enabled('cuda'),
            'autocast_dtype':str(torch.get_autocast_dtype('cuda'))}


def callback_targets(targets, train_config, dataset):
    from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
    from rfdetr.datasets.coco import crowd_regions_from_coco
    cb=COCOEvalCallback(max_dets=train_config.eval_max_dets,eval_backend=train_config.eval_backend)
    return cpu(cb._convert_targets(cpu(targets),crowd_regions=crowd_regions_from_coco(dataset.coco)))


def pixel_predictions(boxes, width, height):
    import torch
    return {'boxes':torch.tensor([[b.xyxy[0]*width,b.xyxy[1]*height,b.xyxy[2]*width,b.xyxy[3]*height] for b in boxes],dtype=torch.float32).reshape(-1,4),
            'scores':torch.tensor([b.confidence for b in boxes],dtype=torch.float32),
            'labels':torch.tensor([b.category for b in boxes],dtype=torch.int64)}


def compare_evaluators(predictions, targets, backend, max_dets):
    """Identical CPU tensors, thresholds, category averaging and detection budget."""
    from rfdetr.training.coco_map import OnePassCocoMeanAveragePrecision
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    args=dict(box_format='xyxy',iou_type='bbox',class_metrics=True,
              max_detection_thresholds=[1,10,max_dets],sync_on_compute=False)
    native=OnePassCocoMeanAveragePrecision(backend=backend,num_classes=12,**args)
    reference=MeanAveragePrecision(backend='pycocotools',**args)
    native.update(predictions,targets);reference.update(predictions,targets)
    n=plain(native.compute());r=plain(reference.compute())
    if n['classes']!=r['classes']: raise ValueError('Evaluator class order differs')
    keys=['map','map_50','map_75','map_per_class',f'mar_{max_dets}',f'mar_{max_dets}_per_class']
    differences={k:float(np.max(np.abs(np.asarray(n[k])-np.asarray(r[k])))) for k in keys}
    return {'backend':backend,'native':n,'reference_pycocotools':r,'max_abs_differences':differences,
            'passed':max(differences.values())<1e-6,
            'contract':{'max_dets':[1,10,max_dets],'iou':plain(native.iou_thresholds),'recall':plain(native.rec_thresholds),
                        'average':'macro over GT-present classes; missing GT classes excluded',
                        'gt_present_classes':sorted({int(v) for t in targets for v in t['labels']})}}


def match_counts(truth, bank):
    from r12_rf_parity_audit import overlaps
    result={}
    for threshold in (.5,.75,.9,.95):
        matches=[];per_class=Counter()
        for stem,gt in truth.items():
            rows=sorted(bank[stem],key=lambda b:-b.confidence)[:100]
            matrix=overlaps(rows,gt);used=set()
            for i,b in enumerate(rows):
                options=[(float(matrix[i,j]),j) for j,g in enumerate(gt) if j not in used and b.category==g.category and matrix[i,j]>=threshold]
                if options:
                    iou,j=max(options);used.add(j);per_class[b.category]+=1
                    matches.append({'stem':stem,'gt_index':j,'class':b.category,'prediction_index':i,'iou':iou,'confidence':b.confidence})
        result[str(threshold)]={'matched':len(matches),'per_class':dict(per_class),'matches':matches}
    return result


def compare_sets(left,right):
    """Score-ranked, class-aware one-to-one IoU matching, independent of query IDs."""
    from r12_rf_parity_audit import overlaps
    output={}
    for threshold in (.5,.75,.9,.95):
        count=0;ious=[];scores=[];total_a=total_b=0
        for stem,aa in left.items():
            a=sorted(aa,key=lambda b:-b.confidence)[:100];b=sorted(right[stem],key=lambda b:-b.confidence)[:100]
            matrix=overlaps(a,b);used=set();total_a+=len(a);total_b+=len(b)
            for i,x in enumerate(a):
                options=[(float(matrix[i,j]),j) for j,y in enumerate(b) if j not in used and x.category==y.category and matrix[i,j]>=threshold]
                if options:
                    v,j=max(options);used.add(j);count+=1;ious.append(v);scores.append(abs(x.confidence-b[j].confidence))
        output[str(threshold)]={'matched':count,'left':total_a,'right':total_b,'mean_iou':float(np.mean(ious)) if ious else None,
                               'mean_abs_score_difference':float(np.mean(scores)) if scores else None}
    return output


def post_evidence(raw, post, target_sizes, num_select):
    """Rebuild pre-official-clamp geometry and compare a fixed FP32 CPU replay."""
    import torch
    from rfdetr.models.postprocess import PostProcess
    from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
    processor=PostProcess(num_select=num_select)
    raw32={k:v.float() for k,v in raw.items()}
    replay=processor(raw32,target_sizes)[0]
    scores,labels,queries=processor._select_topk(raw32['pred_logits'])
    boxes=box_cxcywh_to_xyxy(raw32['pred_boxes'])
    boxes=torch.gather(boxes,1,queries.unsqueeze(-1).expand(-1,-1,4))
    h,w=target_sizes.unbind(1);scale=torch.stack([w,h,w,h],dim=1).float()
    pre=boxes*scale[:,None,:]
    clamped=pre.clamp_min(0).clamp(max=scale[:,None,:])
    original=post['boxes'].float()
    reserved=post['labels']==12
    zero=(original[:,2]<=original[:,0])|(original[:,3]<=original[:,1])
    keep=~reserved & ~zero
    same_labels=torch.equal(replay['labels'],post['labels'])
    summary={'official_clip_changed_rows_fp32':int((pre!=clamped).any(-1).sum()),
             'custom_clip_changed_rows':int((original!=original.clamp_min(0).clamp(max=scale)).any(-1).sum()),
             'filter_order':{'post_rows':len(original),'reserved_removed_first':int(reserved.sum()),
                             'zero_area_foreground_removed_next':int((~reserved & zero).sum()),'retained':int(keep.sum())},
             'fp32_cpu_replay':{'same_labels_in_order':same_labels,
                                'max_abs_pixel_difference_in_order':float((replay['boxes']-original).abs().max()),
                                'max_abs_score_difference_in_order':float((replay['scores']-post['scores'].float()).abs().max())},
             'note':'post is AFTER official PostProcess clamp, BEFORE custom reserved/zero-area filter; CPU FP32 replay may reorder AMP ties'}
    return {'official_pre_clip_fp32':pre,'official_post_clip_fp32':clamped,'query_indices_fp32':queries,
            'post_replay_fp32':replay,'keep_indices':keep.nonzero().flatten(),'summary':summary}


def replay(folder):
    import torch
    from r11_candidate_eval import _read_rows
    from r12_rf_parity_audit import coverage
    folder=Path(folder);meta=json.loads((folder/'inference.json').read_bytes())
    targets=[];truth={};loader_truth={};all_posts={k:[] for k in meta['branches']};converted={k:[] for k in meta['branches']}
    bank={k:_read_rows(folder/f'{k}.json.gz') for k in meta['branches']}
    gt_rows=[];post_checks={k:[] for k in meta['branches']}
    for row in meta['records']:
        stem=row['stem'];h,w=row['orig_size'][0]
        evidence=torch.load(folder/f'{stem}-gt.pt',map_location='cpu',weights_only=False)
        target=evidence['callback_targets'][0];targets.append(target)
        truth[stem]=[Box(int(b[0]),tuple(b[1:5])) for b in evidence['yolo_gt']]
        loader_truth[stem]=[Box(int(c),((float(b[0])+float(b[2]))/(2*w),(float(b[1])+float(b[3]))/(2*h),(float(b[2])-float(b[0]))/w,(float(b[3])-float(b[1]))/h)) for b,c in zip(target['boxes'],target['labels'])]
        gt_rows.append({'stem':stem,**{k:plain(v) for k,v in evidence.items() if k!='loader_targets'},'loader_targets':plain(evidence['loader_targets'])})
        for kind in meta['branches']:
            post=torch.load(folder/f'{stem}-{kind}-post.pt',map_location='cpu',weights_only=False)
            all_posts[kind].append(post)
            converted[kind].append(pixel_predictions(bank[kind][stem],w,h))
            raw=torch.load(folder/f'{stem}-{kind}-raw.pt',map_location='cpu',weights_only=False)[-1]
            audit=post_evidence(raw,post,torch.tensor([[h,w]]),meta['postprocess_num_select'])
            torch.save(audit,folder/f'{stem}-{kind}-post-replay.pt')
            kept=post['boxes'][audit['keep_indices']].float()
            audit['summary']['conversion_roundtrip_max_abs_pixels']=float((kept-converted[kind][-1]['boxes']).abs().max()) if len(kept) else 0.
            post_checks[kind].append({'stem':stem,**audit['summary']})
    (folder/'gt-comparison.json').write_text(json.dumps(gt_rows,indent=2)+'\n',encoding='utf-8')
    scores={}
    for kind in meta['branches']:
        scores[kind]={'full_post':compare_evaluators(all_posts[kind],targets,meta['train_config']['eval_backend'],meta['train_config']['eval_max_dets']),
                      'converted_candidates':compare_evaluators(converted[kind],targets,meta['train_config']['eval_backend'],meta['train_config']['eval_max_dets'])}
    competition={k:score_competition(truth,{s:submit(v,0) for s,v in b.items()}) for k,b in bank.items()}
    result={**meta,'cpu_scores':scores,'postprocess_checks':post_checks,'competition':competition,
            'competition_contract':'original YOLO GT; conf>.001/global top100; strict recall sampling; fixed 12-class macro',
            'gt_present_classes':sorted({b.category for v in truth.values() for b in v}),
            'coverage':{k:coverage(truth,b) for k,b in bank.items()},
            'loader_gt_coverage':{k:coverage(loader_truth,b) for k,b in bank.items()},
            'gt_matches':{k:match_counts(truth,b) for k,b in bank.items()},
            'candidate_set_comparison':{f'{k}_vs_native_fp32':compare_sets(bank['native_fp32'],b) for k,b in bank.items() if k!='native_fp32'} if 'native_fp32' in bank else {},
            'evaluator_parity_passed':all(v[t]['passed'] for v in scores.values() for t in v),
            'artifact_sha256':{p.name:digest(p) for p in folder.iterdir() if p.is_file() and p.name!='audit.json'}}
    (folder/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if not result['evaluator_parity_passed']:raise ValueError('CPU backend parity differs: inspect saved audit.json before more CUDA')
    return result
