"""Fixed RF slot replacement in frozen P2/P13 H600 chains; no head fits or sweeps."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'

METRICS=('mAP50-95','AP75','AP90','AP95')


def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');q.replace(p)


def main(a):
    root=a.root.resolve();run=a.run.resolve();out=run/'fixed_pool';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists(): return
    sys.path[:0]=[str(root/'runs/ops/frozen-inference-20261211/source'),str(root),
                  str(root/'runs/ops/spatial-edge-20261207/inputs/source')]
    import replay as R
    import flip_rules as K
    import numpy as np
    from e05_competition_eval import top_predictions
    from dfine_bootstrap import Prepared
    d=R.load(argparse.Namespace(root=root,out=out/'inputs',views=root/'runs/ops/flip-tta-20261211/views',
              closeout=root/'runs/ops/ecdet-closeout-fusion-20261210'))
    P,E=d['P'],d['E'];stems=d['stems'];truth=d['truth'];nms=d['nms']
    scene_manifest=P.read(root/'runs/val/mmd-r26/data/manifest.json')
    train_scenes={scene_manifest['scenes'][s] for s in scene_manifest['train']}
    novel=[s for s in stems if scene_manifest['scenes'][s] not in train_scenes]
    history={50:root/'runs/val/mmd-r12-rf-native/job-20261128-212135/result',
             100:root/'runs/val/mmd-r12-rf-native/job-20261128-210723/result'}
    records=[r for r in d['records'] if r['name']=='RF-native-Final']
    if len(records)!=1 or float(records[0]['weight'])!=4:
        raise RuntimeError('Frozen RF Final slot not identified')
    # Best/C4 are DEIMv2, not RF. RF occurs once in the base WBF stream;
    # both original and hflip chains consume that same stream. Their native
    # supplement pools use C4 and Best only and therefore stay unchanged.
    plan=dict(contexts=K.CONTEXTS,rf_slot=records[0],replacement_weight=4,
              usage_inventory=dict(wbf=['RF-native-Final'],native_supplement=['C4 (DEIMv2)','Best (DEIMv2)'],
                                   witness_features=['R6 (D-FINE)','R7 (DEIMv2)']),
              chains=['P2+ECDet2','P13+ECDet2','P2+ECDet2+hflip','P13+ECDet2+hflip'],
              endpoints=[50,100],primary=100,head_fits=0,weight_search=False,test_reads=0,
              historical_epoch50='Historical Best happens to be epoch50; selection bias disclosed',
              novel_images=len(novel),scene_manifest=str(root/'runs/val/mmd-r26/data/manifest.json'))
    write(out/'plan.json',plan)
    for epoch,folder in history.items():
        rep=P.read(folder/'report.json')
        if rep['ema_identity']['completed_epochs']!=epoch: raise RuntimeError('Historical RF endpoint mismatch')
        if not (folder/'candidates.json.gz').exists(): raise FileNotFoundError(folder)
    if a.prepare:
        smoke={}
        summary=P.read(root/'runs/ops/ecdet-closeout-fusion-20261210/results/summary.json')
        for label,cid in K.CONTEXTS.items():
            for flip in (False,True):
                d['original_job']=summary[cid]['job']
                ss,job=R.streams(d,flip)
                s=stems[0]
                smoke[label+('-hflip' if flip else '')]=dict(final_candidates=len(R.trace(d,s,ss,job)['final']))
        write(out/'cpu_prepared.json',dict(passed=True,plan=plan,actual_fusion_loaded=True,
                real_one_image_chain=smoke,frozen_h600_images=len(stems),truth_objects=sum(map(len,truth.values())),gpu_forwards=0))
        return
    # Scene-paired resampling is descriptive under the repeatedly used H600;
    # the predeclared endpoints and frozen heads are never selected by its CI.
    scene={r['stem']:r['scene'] for rows in d['folds'] for r in rows}
    scenes=sorted(set(scene.values()));sid=np.array([scenes.index(scene[s]) for s in stems])
    draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
    def score(bank):
        met=E.metrics(truth,bank)
        prep=Prepared(bank,truth,stems)
        boots=np.array([prep.evaluate(w) for w in draws])
        unshared=E.metrics({s:truth[s] for s in novel},{s:bank[s] for s in novel})
        return dict(metrics={k:met[k] for k in METRICS},unshared_metrics={k:unshared[k] for k in METRICS}),boots
    def paired(new,old):
        delta=100*(new-old);r={}
        for k,i in [('mAP50-95',None),('AP75',5),('AP90',8),('AP95',9)]:
            v=delta.mean(1) if i is None else delta[:,i]
            r[k]=dict(ci95_pp=np.percentile(v,[2.5,97.5]).tolist(),fraction_positive=float((v>0).mean()))
        return r
    single={};boot={}
    for epoch in (50,100):
        for name,path in [(f'R12-e{epoch}',history[epoch]/'candidates.json.gz'),
                          (f'lowenc-e{epoch}',run/f'epoch{epoch}/candidates.json.gz')]:
            bank=P.read_candidate_rows(path,stems)
            bank={s:top_predictions(nms([b for b in bank[s] if b.confidence>.001],.7)) for s in stems}
            single[name],boot[name]=score(bank)
        name=f'lowenc-e{epoch}';ref=f'R12-e{epoch}'
        single[name]['delta_vs_R12_pp']={k:100*(single[name]['metrics'][k]-single[ref]['metrics'][k]) for k in METRICS}
        single[name]['scene_paired_vs_R12']=paired(boot[name],boot[ref])
    tail={}
    for prefix in ('R12','lowenc'):
        tail[prefix]=dict(delta_100_minus_50_pp={k:100*(single[f'{prefix}-e100']['metrics'][k]-single[f'{prefix}-e50']['metrics'][k]) for k in METRICS},
                          scene_paired=paired(boot[f'{prefix}-e100'],boot[f'{prefix}-e50']))
    # Native historical curves retain their own evaluator scale.
    native=[]
    with (root/'runs/rgbdt/mmd-r12-rf-M-1024-b2-a8-20261127-221714-train/metrics.csv').open() as f:
        for row in csv.DictReader(f):
            if row.get('epoch') in ('49','99') and row.get('val/ema_mAP_50_95'):
                native.append({k:v for k,v in row.items() if k=='epoch' or k.startswith('val/ema_')})
    tail['change_in_100_minus_50_pp']={k:tail['lowenc']['delta_100_minus_50_pp'][k]-tail['R12']['delta_100_minus_50_pp'][k] for k in METRICS}
    write(out/'single.json',dict(endpoints=single,tail=tail,historical_native=native,
          new_native={str(e):P.read(run/f'epoch{e}/score.json')['native_coco'] for e in (50,100)},
          native_vs_unified='Keep native COCO AP and competition AP distinct'))
    # Only Final100 replaces the fixed parent. Epoch50 remains a single-model
    # diagnostic; it never competes for the fusion slot.
    fresh=P.read_candidate_rows(run/'epoch100/candidates.json.gz',stems)
    fresh={s:nms(fresh[s],.7) for s in stems}
    results={}
    summary=P.read(root/'runs/ops/ecdet-closeout-fusion-20261210/results/summary.json')
    for label,cid in K.CONTEXTS.items():
        for flip in (False,True):
            d['original_job']=summary[cid]['job']
            ss,job=R.streams(d,flip)
            replacement=[(n,fresh if n=='RF-native-Final' else bank,w) for n,bank,w in ss]
            control_path=(root/f'runs/ops/flip-tta-20261211/h600/{label}-hflip/predictions.json.gz' if flip else
                          root/f'runs/ops/ecdet-closeout-fusion-20261210/results/{cid}/predictions.json.gz')
            control=E.unpack(P.read(control_path))
            name=label+('-hflip' if flip else '')
            path=out/name/'predictions.json.gz'
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists(): pred=E.unpack(P.read(path))
            else:
                pred={s:R.trace(d,s,replacement,job)['final'] for s in stems}
                E.save_bank(path,pred)
            base,b0=score(control);new,b1=score(pred)
            results[name]=dict(control=base,replacement=new,
                 delta_pp={k:100*(new['metrics'][k]-base['metrics'][k]) for k in METRICS},
                 scene_paired=paired(b1,b0),prediction_path=str(path))
            write(out/'pool_results.json',results)
            print(name,new['metrics'],flush=True)
    gain=single['lowenc-e100']['metrics']['mAP50-95']-single['R12-e50']['metrics']['mAP50-95']
    write(out/'complete.json',dict(status='complete',exit_code=0,plan=plan,single=single,tail=tail,pools=results,
          final100_minus_historical50_pp=100*gain,
          interpretation='Compare final100 with historical50 explicitly; matching it is restored tail quality, not a breakthrough',
          limitations=['Two active changes: encoder LR and EMA skip semantics; not strict single-variable causality.',
                       'Historical epoch50 was H600-selected Best; new epoch50 was specified before training.',
                       'H600 repeatedly used; shared-scene and unshared proxy performance are not external generalization.',
                       'No online improvement claim from validation results.'],test1000_read=False,head_fits=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--prepare',action='store_true');main(p.parse_args())
