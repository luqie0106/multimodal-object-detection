"""Selected, descriptive paired-scene intervals; reuse accepted fast AP code."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse,json,sys,time
from pathlib import Path

def main(a):
    root=a.root.resolve();os.chdir(root)
    sys.path[:0]=[str(root),str(root/'runs/ops/spatial-edge-20261207/inputs/source')]
    import numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from research.rpsb_final60_pool import sha,write
    from dfine_bootstrap import Prepared
    results=P.read(a.results/'summary.json');assert P.read(a.results/'complete.json')['exit_code']==0
    screen=sorted([r for k,r in results.items() if k.endswith('-ECDet2') and r['delta_pp']['mAP50-95']>0],key=lambda r:-r['metrics']['mAP50-95'])[:2]
    pairs=[]
    for r in screen:
        base=r['job']['baseline']
        choices=[(k,v) for k,v in results.items() if v['job'].get('baseline')==base and v['job']['kind']=='ecdet-add' and 'NMS100' not in k]
        best=max(choices,key=lambda kv:kv[1]['metrics']['mAP50-95'])[0]
        pairs.append((best,base))
    spec=P.read(root/'mmd_r38_r39_v16.json');stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
    truth,_=E.truth_inputs(root,spec,stems);folds=P.read(Ev.checked(root,spec['folds']))['folds']
    scene={r['stem']:r['scene'] for fold in folds for r in fold};scenes=sorted(set(scene.values()));sid=np.array([scenes.index(scene[s]) for s in stems])
    draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
    out=a.results.parent/'stability';out.mkdir(exist_ok=True)
    plan={'pairs':pairs,'scenes':len(scenes),'draws':600,'seed':20261207,'selection':'top two positive screen contexts by absolute mAP, best of declared weights1/2/4; descriptive after selection, no multiplicity adjustment','summary_sha256':sha(a.results/'summary.json')}
    write(out/'plan.json',plan);values={};points={};fold_values={}
    for name in sorted({n for pair in pairs for n in pair}):
        p=a.results/name/'predictions.json.gz';assert sha(p)==results[name]['prediction_sha256'];cache=out/(name+'.npz')
        if cache.exists():
            z=np.load(cache);assert str(z['prediction_sha256'])==sha(p);values[name]=z['draws'];points[name]=z['point'];fold_values[name]=z['folds'];continue
        t=time.monotonic();prep=Prepared(E.unpack(P.read(p)),truth,stems);point=prep.evaluate(np.ones(len(stems),dtype=np.int64))
        ref=np.array([results[name]['metrics']['by_iou'][f'{.5+.05*i:.2f}'] for i in range(10)])
        assert np.max(np.abs(point-ref))<1e-9
        val=np.array([prep.evaluate(d) for d in draws]);fv=[]
        for rows in folds:
            ss={r['stem'] for r in rows};fv.append(prep.evaluate(np.array([int(s in ss) for s in stems])))
        np.savez(cache,prediction_sha256=sha(p),draws=val,point=point,folds=fv)
        values[name]=val;points[name]=point;fold_values[name]=np.array(fv)
        print('BOOT',name,round(time.monotonic()-t,1),flush=True)
    result={}
    for x,y in pairs:
        delta=100*(values[x]-values[y]);point=100*(points[x]-points[y]);stats={}
        for m,i in [('mAP50-95',None),('AP75',5),('AP90',8),('AP95',9)]:
            d=delta.mean(1) if i is None else delta[:,i]
            stats[m]={'delta_pp':float(point.mean() if i is None else point[i]),'ci95_pp':np.percentile(d,[2.5,97.5]).tolist(),'fraction_positive':float((d>0).mean())}
        stats['fold_delta_mAP_pp']=(100*(fold_values[x]-fold_values[y]).mean(1)).tolist();result[x+' vs '+y]=stats
    write(out/'result.json',{'plan':plan,'pairs':result,'exit_code':0})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--results',type=Path,required=True);main(p.parse_args())
