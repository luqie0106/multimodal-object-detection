"""Minimal final-output residual analysis using existing coverage helpers."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse,json,sys
from pathlib import Path

def main(a):
    root=a.root.resolve();os.chdir(root);sys.path.insert(0,str(root))
    import numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from research.rpsb_final60_pool import sha,write
    from rpsb_final60_complementarity import best_per_gt,box_errors,corr
    from e05_competition_eval import CLASSES
    b=a.base;assert P.read(b/'results/complete.json')['exit_code']==0 and P.read(b/'delivery/receipt.json')['exit_code']==0
    selected=P.read(b/'delivery/production-recipes.json')['recipes'][0];name=selected['id'];base=selected['job']['baseline']
    result=P.read(b/'results/summary.json');sources={}
    banks={}
    for n,k in [('baseline_final',base),('fused_final',name)]:
        p=b/'results'/k/'predictions.json.gz';assert sha(p)==result[k]['prediction_sha256'];banks[n]=E.unpack(P.read(p));sources[n]={'path':str(p),'sha256':sha(p)}
    run=root/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export'
    score=P.read(run/'final_ema_h600_score.json')
    for n,f,key in [('ecdet_raw','raw_top300','raw_sha256'),('ecdet_final','nms70_top100','nms_sha256')]:
        p=run/f'final_ema_h600_{f}.json';assert sha(p)==score[key];banks[n]=E.unpack(P.read(p)['rows']);sources[n]={'path':str(p),'sha256':sha(p)}
    spec=P.read(root/'mmd_r38_r39_v16.json');stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
    assert all(set(v)==set(stems) for v in banks.values());truth,dims=E.truth_inputs(root,spec,stems)
    coverage=E.coverage(truth,dims,banks)
    best={n:best_per_gt(truth,banks[n],stems,E) for n in banks}
    unique={};fields=('dx_gtw','dy_gth','log_width_ratio','log_height_ratio');ea={k:[] for k in fields};eb={k:[] for k in fields}
    for t in (.75,.9,.95):
        total={'gt':4028,'baseline_uncovered':0,'raw_new':0,'ecdet_final_new':0,'retained_in_fused':0,'fused_new':0,'fused_lost':0,'joint_uncovered_raw':0}
        cls={c:{'gt':0,'baseline_uncovered':0,'raw_new':0,'ecdet_final_new':0,'retained_in_fused':0,'fused_new':0,'fused_lost':0} for c in CLASSES}
        sizes={s:{'gt':0,'baseline_uncovered':0,'raw_new':0,'ecdet_final_new':0,'retained_in_fused':0,'fused_new':0,'fused_lost':0} for s in ('small','medium','large')}
        for s in stems:
            qs={n:best[n][s]['iou'] for n in best};w,h=dims[s]
            for i,g in enumerate(truth[s]):
                old=qs['baseline_final'][i]>=t;raw=qs['ecdet_raw'][i]>=t;final=qs['ecdet_final'][i]>=t;fused=qs['fused_final'][i]>=t
                vals={'baseline_uncovered':not old,'raw_new':not old and raw,'ecdet_final_new':not old and final,'retained_in_fused':not old and raw and fused,'fused_new':not old and fused,'fused_lost':old and not fused}
                total['joint_uncovered_raw']+=int(not old and not raw)
                area=g.xywh[2]*w*g.xywh[3]*h;scale='small' if area<32**2 else 'medium' if area<96**2 else 'large'
                for target in (total,cls[CLASSES[g.category]],sizes[scale]):
                    if target is not total:target['gt']+=1
                    for k,v in vals.items():target[k]+=int(v)
        unique[f'{t:.2f}']={'all':total,'by_class':cls,'by_size':sizes}
    for s in stems:
        aa=best['baseline_final'][s];bb=best['ecdet_raw'][s]
        for i,g in enumerate(truth[s]):
            if aa['iou'][i]<.5 or bb['iou'][i]<.5:continue
            x=box_errors(g,aa['box'][i]);y=box_errors(g,bb['box'][i])
            for k in fields:ea[k].append(x[k]);eb[k].append(y[k])
    write(b/'delivery/complementarity.json',{'exit_code':0,'selected':name,'baseline':base,'sources':sources,
        'source_sha256':{p:sha(root/p) for p in ['r38_r39_evaluate.py',str(b/'source/rpsb_final60_complementarity.py')]},
        'reference':'strong pool FINAL predictions, not union of all raw input streams',
        'interpretation':'GT-wise best same-class IoU; can reuse predictions across GTs; not one-to-one recall, AP or an AP upper bound. Retention is GT identity, not candidate identity. Size uses original pixel area32^2/96^2; class counts include denominators.',
        'coverage':coverage,'new_final_residual_coverage':unique,
        'common_localization':{'common_gt_iou50':len(ea[fields[0]]),'rule':'both baseline FINAL and ECDet raw best same-class box IoU>=.5','signed_residual_pearson':{k:corr(ea[k],eb[k]) for k in fields}}})
    print({k:v['all'] for k,v in unique.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--base',type=Path,required=True);main(p.parse_args())
