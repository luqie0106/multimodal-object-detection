"""Frozen Train1400 query opportunity diagnosis; no training or criterion changes."""
import argparse, importlib, json, os, resource, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from research.heterogeneous_kd import train as R
from research.heterogeneous_kd import response as B
from research.heterogeneous_kd.cache import TeacherCache


def collect(a):
    start=time.monotonic(); cpu=time.process_time(); torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    sys.modules['_mmd_native_kd_response']=B
    with R.gpu_lease(R.DEFAULT_GPU_LOCK,'cuda'):
        R.resource_preflight(torch,'cuda')
        np_,torch_,N,T,base,cfg,ds,ctx,names,indices,meta,cp=R.load_runtime(a.root,a.out,'cuda')
        caches=[TeacherCache(a.root/'runs/ops/heterogeneous-kd-20261210/full-cache-c4e3791'/t) for t in ('C4','ECDet')]
        ck=a.root/'runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth'
        if R.sha(ck)!=R.STUDENT_SHA: raise ValueError('student identity changed')
        model,detector,bridge,trunk=T.make_model(torch,a.root,cfg,'rgb',torch.device('cuda'))
        state=torch.load(ck,map_location='cpu',weights_only=False)
        model.load_state_dict(state['ema']['module'],strict=True); del state
        T.rebind_trunk(model); model.eval()
        matcher=cfg.criterion.matcher.cpu(); mod=importlib.import_module(type(matcher).__module__)
        original=mod.linear_sum_assignment; captured=[]
        def capture(c):
            captured.append(np.asarray(c).copy()); return original(c)
        mod.linear_sum_assignment=capture
        order=np.random.default_rng(20261210).permutation(len(names))[:a.images]
        events=0.; done=0
        for ix in order:
            name=names[ix]; path=a.out/(str(int(ix))+'.npz')
            if path.exists(): continue
            if time.monotonic()-start>840: break
            (image,target),_=R.canonical_sample(torch,np,ds,name,indices,caches)
            gt=B.cxcywh_to_xyxy(target['boxes'].float()); labels=target['labels'].long()
            teacher_boxes=torch.zeros_like(gt); teacher_iou=torch.zeros(len(gt)); family=np.full(len(gt),-1)
            for fi,c in enumerate(caches):
                row=c.get(name); tb=torch.from_numpy(row['boxes']); p=torch.from_numpy(row['class_probabilities'])
                iou=B.pair_iou(tb,gt); legal=(p.argmax(-1)[:,None]==labels[None]) & (iou>=.5)
                rr,cc=linear_sum_assignment(torch.where(legal,1-iou,1e6).numpy())
                for q,g in zip(rr,cc):
                    if legal[q,g] and iou[q,g]>teacher_iou[g]:
                        teacher_boxes[g]=tb[q]; teacher_iou[g]=iou[q,g]; family[g]=fi
            ev0=torch.cuda.Event(enable_timing=True); ev1=torch.cuda.Event(enable_timing=True)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                ev0.record(); output=model(image.cuda(),None); ev1.record()
            torch.cuda.synchronize(); events+=ev0.elapsed_time(ev1)/1000
            out={k:output[k].detach().float().cpu() for k in ('pred_logits','pred_boxes')}
            captured.clear(); native=matcher(out,[target],epoch=99)['indices'][0]
            cost=captured[0]; assignment=np.empty(len(gt),dtype=np.int64); assignment[native[1].numpy()]=native[0].numpy()
            boxes=B.cxcywh_to_xyxy(out['pred_boxes'][0]); probs=out['pred_logits'][0].sigmoid()
            np.savez_compressed(path,name=name,manifest_index=ix,cost=cost,native=assignment,
                boxes=boxes.numpy(),logits=out['pred_logits'][0].numpy(),gt=gt.numpy(),labels=labels.numpy(),
                teacher_boxes=teacher_boxes.numpy(),teacher_iou=teacher_iou.numpy(),teacher_family=family,
                gt_iou=B.pair_iou(boxes,gt).numpy(),teacher_similarity=B.pair_iou(boxes,teacher_boxes).numpy(),
                probability=probs[:,labels].numpy(),correct=(probs.argmax(-1)[:,None]==labels[None]).numpy())
            done+=1
            if done%32==0: print(json.dumps({'new_images':done,'forward_gpu_s':events}),flush=True)
        info={'new_images':done,'requested_images':a.images,'wall_s':time.monotonic()-start,'cpu_s':time.process_time()-cpu,
            'forward_gpu_s':events,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'student_checkpoint':str(ck),'student_sha256':R.STUDENT_SHA,
            'cache_manifests':{c.teacher_id:R.sha(c.root/'manifest.json') for c in caches},'train_sha256':N.TRAIN_JSON_SHA,
            'native_matcher':{k:getattr(matcher,k) for k in ('change_matcher','matcher_change_epoch','iou_order_alpha','cost_class','cost_bbox','cost_giou')},
            'matcher_sha256':R.sha(Path(mod.__file__)),'criterion_sha256':R.sha(cp),'script_sha256':R.sha(Path(__file__)),
            'source_commit':(Path(__file__).resolve().parents[2]/'SOURCE_COMMIT').read_text().strip(),
            'view':'eval, deterministic square1024, exact RGB SHA checked against both teachers; BF16; no DN/augmentation',
            'epoch':99}
        (a.out/f'collection-{a.images}.json').write_text(json.dumps(info,indent=2)+'\n'); print(json.dumps(info),flush=True)


def analyze(a):
    start=time.monotonic(); cpu=time.process_time(); rows=[]; totals={'images':0,'gt':0,'teacher_better':0}; settings={str(r):[] for r in (.01,.05)}
    for path in sorted(a.out.glob('*.npz'),key=lambda p:int(p.stem)):
        with np.load(path) as z: d={k:z[k] for k in z.files}
        c=d['cost']; old=d['native']; g=np.arange(len(old)); iou=d['gt_iou']; prob=d['probability']; cor=d['correct']
        scale=max(float(np.median(np.abs(c[old,g]))),1e-6)
        trusted=(d['teacher_iou']>=.75)&(d['teacher_iou']>=iou[old,g]+.05)
        totals['images']+=1; totals['gt']+=len(g); totals['teacher_better']+=int(trusted.sum())
        for ratio in (.01,.05):
            eps=ratio*scale
            near=c<=c[old,g][None,:]+eps
            other=near.copy(); other[old,g]=False
            opportunity=trusted & other.any(0)
            bonus=eps*d['teacher_similarity']*near*opportunity[None,:]
            rr,cc=linear_sum_assignment(c-bonus); new=np.empty_like(old);new[cc]=rr
            change=new!=old; di=iou[new,g]-iou[old,g]; dp=prob[new,g]-prob[old,g]; dc=c[new,g]-c[old,g]
            for j in g:
                settings[str(ratio)].append({'image':str(d['name']),'class':int(d['labels'][j]),'gt':int(j),'teacher_better':bool(trusted[j]),
                    'near_alternative':bool(other[:,j].any()),'opportunity':bool(opportunity[j]),'changed':bool(change[j]),
                    'old_query':int(old[j]),'new_query':int(new[j]),'old_iou':float(iou[old[j],j]),'new_iou':float(iou[new[j],j]),
                    'delta_iou':float(di[j]),'delta_probability':float(dp[j]),'delta_native_cost':float(dc[j]),
                    'old_correct':bool(cor[old[j],j]),'new_correct':bool(cor[new[j],j]),'collateral':bool(change[j] and not opportunity[j]),
                    'teacher_iou':float(d['teacher_iou'][j]),'epsilon':eps})
    report={'totals':totals,'conditions':{'teacher_min_iou':.75,'teacher_advantage':.05,'band_fraction_of_median_abs_native_assigned_cost':[.01,.05],
        'bonus':'epsilon * IoU(query,teacher), only native-cost-near entries of eligible columns; full global Hungarian; native assignment feasible',
        'teacher':'best GT IoU of same-class IoU>=.5 globally one-to-one C4/ECDet assignments'},'settings':{}}
    for key,rs in settings.items():
        changes=[r for r in rs if r['changed']]; opp=[r for r in rs if r['opportunity']]
        summary={'opportunity':len(opp),'changed':len(changes),'changed_images':len({r['image'] for r in changes}),
            'positive_iou':sum(r['delta_iou']>1e-4 for r in changes),'negative_iou':sum(r['delta_iou']< -1e-4 for r in changes),
            'positive_iou_ge02':sum(r['delta_iou']>=.02 for r in changes),'negative_iou_le02':sum(r['delta_iou']<=-.02 for r in changes),
            'collateral_changed':sum(r['collateral'] for r in changes),'collateral_negative':sum(r['collateral'] and r['delta_iou']< -1e-4 for r in changes),
            'class_correct_lost':sum(r['old_correct'] and not r['new_correct'] for r in changes),
            'class_correct_gained':sum(not r['old_correct'] and r['new_correct'] for r in changes)}
        for field in ('delta_iou','delta_probability','delta_native_cost'):
            vals=[r[field] for r in changes]; summary[field]={'sum':sum(vals),'mean':float(np.mean(vals)) if vals else None,'quantiles':np.quantile(vals,[0,.25,.5,.75,1]).tolist() if vals else []}
        summary['by_class']={str(k):{'gt':sum(r['class']==k for r in rs),'opportunity':sum(r['class']==k for r in opp),'changed':sum(r['class']==k for r in changes),'delta_iou_sum':sum(r['delta_iou'] for r in changes if r['class']==k)} for k in range(12)}
        per_image={im:sum(r['changed'] for r in rs if r['image']==im) for im in {r['image'] for r in changes}}
        summary['top_changed_images']=sorted(per_image.items(),key=lambda x:-x[1])[:10]
        report['settings'][key]=summary
        with (a.out/f'gt-diagnostic-{key}.jsonl').open('w') as f:
            for r in rs:f.write(json.dumps(r)+'\n')
    report.update(analysis_wall_s=time.monotonic()-start,analysis_cpu_s=time.process_time()-cpu)
    (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/luqie/projects/mmd'));p.add_argument('--out',type=Path,required=True);p.add_argument('--images',type=int,default=64);p.add_argument('--analyze-only',action='store_true');a=p.parse_args()
    if not a.analyze_only:collect(a)
    analyze(a)
