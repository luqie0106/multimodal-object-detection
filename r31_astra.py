"""R31-Astra: H600 source-capacity credit, Windows candidate-only research."""
import os
import sys
if os.name != 'nt' or not __debug__:
    raise RuntimeError('Windows CPU, with assertions enabled, required')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '2'
import gc
import json
import platform
import time
from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
import psutil
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import r14_astra_research as R
import r15_score as P
from e05_competition_eval import Box, CLASSES, IOU_THRESHOLDS, valid_box
from postproc_eval import fuse, submit, CUTOFF
from r29_astra_core import best_quality
from r9_cpu.util import arr, iou_matrix, same_class_iou
from r4b_evaluate import scene_resamples, rank_diagnostics
from r9_validate_cpu import weighted_metrics

CFG = R.read('r31_astra_config.json')
OUT = Path('runs/research/mmd-r31-astra')
E = OUT/'evidence'
R29 = Path('runs/research/mmd-r29-astra')
TS = np.array(CFG['witness_thresholds'])


def dump(name, value):
    R.save(E/name, value)


def safe_memory():
    # Back off on the research side only, including if system commit is tight.
    if psutil.virtual_memory().available < 1800 * 2**20:
        raise RuntimeError('Low available physical memory; yield to existing workloads')


def source(key, stems):
    name, h, cp = CFG['sources'][key]
    p = OUT/'input'/(name+'.json.gz'); m = R.read(p.with_suffix(''))
    assert P.sha(p) == m['candidate_sha256'] == h and m['checkpoint_sha256'] == cp
    assert m['holdout_sha256'] == 'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
    assert m['status'] == 'complete' and m['image_count'] == 600 and m['num_top_queries'] == 300
    assert m['ir_override'] == ('zero' if key.startswith('Z') else 'none')
    assert m['train_holdout_disjoint']['overlap'] == 0 and m['train_holdout_disjoint']['train_images'] == 1400
    rows = P.read_candidate_rows(p, stems); assert sum(map(len,rows.values())) == m['candidates_total']
    dump('inputs/'+key+'.json', dict(path=str(p), sidecar_sha256=P.sha(p.with_suffix('')), **m))
    return rows


def q(rows, gt):
    return best_quality(rows, gt)[0]


def score(name, gt, pred):
    sc = R.metrics(gt, pred)
    path = OUT/'predictions'/(name+'.json.gz'); R.cache(path, pred)
    result = dict(metrics=sc, rows=sum(map(len,pred.values())), prediction_path=str(path),
                  prediction_sha256=P.sha(path), config_sha256=P.sha('r31_astra_config.json'))
    dump('scores/'+name+'.json', result)
    print(name, ' '.join(f'{k}={sc[k]*100:.7f}' for k in R.KEYS), flush=True)
    return sc


def build():
    assert not (E/'build.json').exists()
    assert P.sha(CFG['v12_recipe']) == CFG['v12_recipe_sha256']
    assert P.sha(CFG['enhanced']) == CFG['enhanced_sha256']
    d = R.load(); stems=d['stems']; gt=d['truth']; del d['banks']['B']
    names, weights = R.components(d, dict(Y=3.5,R=2,D=2,F=4)); weights += [4]
    local = R.unpack(R.read(CFG['enhanced'])); assert set(local)==set(stems)
    old = R.unpack(R.read(R29/'supplement/predictions/Replace-A.json.gz'))
    new = [source(k,stems) for k in ('R6','R7')]
    ix=R.read(R29/'inference/index.json'); assert P.sha(R29/'inference/index.json')=='e72989095f13f7d244120d2efa2d537aeca658cae4b648fa08e3908cad9073b3'
    assert P.sha(R29/'objects.json.gz')=='4c845ed179b5b8b2acaa4a092b480ec3eec1b518ddad983e07807380f223f7bb'
    prior={(r['stem'],r['j']):r['q_union'] for r in R.read(R29/'objects.json.gz')}
    ref, cross, pool, qualities = {}, {}, {}, []
    assert len(names)==15 and sum(weights)==15.5
    for i,s in enumerate(stems):
        if i%40==0: safe_memory()
        per=[R.nms(d['banks'][n][s],.7) if n=='F' else d['banks'][n][s] for n in names]+[local[s]]
        ref[s]=submit(fuse(per,.75,weights),0); assert ref[s]==old[s],s
        both=fuse(per+[R.nms(bank[s],.7) for bank in new],.75,weights+[.5,.5])
        pool[s]=sorted((b for b in both if b.confidence>CUTOFF and valid_box(b)),key=lambda b:-b.confidence)[:200]
        cross[s]=submit(pool[s],0); assert cross[s]==submit(both,0)
        shard=R29/'inference'/(s+'.json.gz'); assert P.sha(shard)==ix['shards'][s]
        views=R.read(shard)['views']; accepted=R.unpack({'s':sum((views[str(k)]['accepted'] for k in range(4)),[])})['s']
        h=np.maximum(q(accepted,gt[s]),[prior[s,j] for j in range(len(gt[s]))])
        qs=[q(bank[s],gt[s]) for bank in new]; qualities.extend(zip(h,*qs))
    del d, local, new, old; gc.collect()
    hist,l,r=np.array(qualities).T
    stats={str(t):dict(hist=int(sum(hist>=t)), R6_only_vs_hist=int(sum((l>=t)&(hist<t))),
          R7_only_vs_hist=int(sum((r>=t)&(hist<t))),shared_new=int(sum((r>=t)&(l>=t)&(hist<t)))) for t in TS}
    for name,rows in [('V12',ref),('Cross',cross)]:
        metrics=score(name,gt,rows); assert abs(metrics[R.KEYS[0]]-CFG['references'][name])<1e-12
    p=OUT/'cross200.json.gz'; R.cache(p,pool)
    dump('build.json',dict(proposals=str(p),proposal_sha256=P.sha(p),proposal_rows=sum(map(len,pool.values())),
         history_plus_raw_four_windows=stats,names=names+['FullLocal-A'],weights=weights,
         v12_equals_historical_rows=True,admission='R14 loader verifies H600 and member hashes; R29 full pretop cache and 600 raw accepted shards verified',
         ground_truth=4028,images=600,index_sha256=P.sha(R.INDEX)))


def context(rows):
    c,x,s=arr(rows); m=iou_matrix(x,x)*(c[:,None]==c[None,:]); prev=np.tril(m,-1)
    rival=prev.argmax(1); ov=prev.max(1); wh=x[:,2:]-x[:,:2]
    return np.column_stack([s,np.arange(len(s))/100,np.log(wh),ov,np.where(ov>0,s[rival],0),
                            (prev>=.5).sum(1),(m>=.5).sum(1)-1])


def credit(rows, native):
    """An observation can vouch for only one output per IoU threshold and source.

    Go in initial output order. Best still-available witness by IoU*confidence,
    compare with the unrestricted best. A distinct native observation supports
    a second nearby object; a previously spent witness offers no fresh credit.
    """
    c,x,s=arr(rows); k,z,p=arr(native); m=iou_matrix(x,z)*(c[:,None]==k[None,:])
    out=np.zeros((len(rows),len(TS)*3))
    for j,t in enumerate(TS):
        a=np.where(m>=t,m*p,0); rem=a.copy()
        for i in range(len(rows)):
            if len(p)==0: break
            b=rem[i].argmax(); fresh=rem[i,b]; total=a[i].max()
            out[i,3*j:3*j+3]=[total,fresh,total-fresh]
            if fresh: rem[i+1:,b]=0
    return out


def target(rows,gt):
    """Per-row marginal TP utility under ORIGINAL order; supervision only."""
    m=same_class_iou(gt,rows); y=np.zeros(len(rows))
    if not len(gt): return y
    for t in IOU_THRESHOLDS:
        a=m.copy()
        for i in range(len(rows)):
            j=a[i].argmax()
            if a[i,j]>=t: y[i]+=1; a[i+1:,j]=0
    return y/len(IOU_THRESHOLDS)


def study():
    assert not (E/'paired.json').exists(); d=R.load(members=False); ss=d['stems']; gt=d['truth']
    a=R.read(E/'build.json'); p=Path(a['proposals']); assert P.sha(p)==a['proposal_sha256']
    pool=R.unpack(R.read(p)); assert list(pool)==ss
    scene=R.read(d['index']['h600']['scene_groups']['path'])['scene_groups']; groups=np.array([scene[s] for s in ss]); assert len(set(groups))==364
    folds=list(GroupKFold(5).split(ss,groups=groups)); image=np.repeat(np.arange(600),[len(pool[s]) for s in ss])
    base=np.vstack([context(pool[s]) for s in ss]); y=np.concatenate([target(pool[s],gt[s]) for s in ss]); assert len(y)==len(image)
    foldid=np.full(600,-1); arms=CFG['arms']; dump('split.json',{'folds':[[dict(stem=ss[i],scene=groups[i]) for i in te] for tr,te in folds]})
    for j,(tr,te) in enumerate(folds): assert set(groups[tr]).isdisjoint(groups[te]); foldid[te]=j
    assert min(foldid)==0
    metrics={n:R.read(E/'scores'/(n+'.json'))['metrics'] for n in ('V12','Cross')}; modelsha={}
    paths={n:OUT/'predictions'/(n+'.json.gz') for n in [*metrics,*arms]}
    cache={}
    for arm,keys in zip(arms,[[],['Z6','Z7'],['R6','R7'],['R6','R7']]):
        features=[base]; safe_memory()
        for key in keys:
            if key not in cache:
                b=source(key,ss); cache[key]=np.vstack([credit(pool[s],R.nms(b[s],.7)) for s in ss]).astype('float32'); del b;gc.collect()
            features.append(cache[key][:,::3] if arm=='FreeSupport' else cache[key])
        X=np.column_stack(features).astype('float32'); pred=np.full(len(y),np.nan)
        for j,(tr,te) in enumerate(folds):
            test=foldid[image]==j; head=HistGradientBoostingRegressor(**CFG['head']).fit(X[~test],y[~test]); pred[test]=head.predict(X[test]);
            mp=OUT/'models'/f'{arm}-{j}.joblib';mp.parent.mkdir(exist_ok=True);joblib.dump(head,mp);modelsha[str(mp)]=P.sha(mp)
        assert np.isfinite(pred).all(); out={}; pos=0
        for s in ss:
            rows=pool[s]; out[s]=submit([Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(u,.001,1)))) for b,u in zip(rows,pred[pos:pos+len(rows)])],0);pos+=len(rows)
        metrics[arm]=score(arm,gt,out); del out
        if arm=='RealCredit' and metrics[arm][R.KEYS[0]] >= metrics['Cross'][R.KEYS[0]]+.001:
            head=HistGradientBoostingRegressor(**CFG['head']).fit(X,y);mp=OUT/'models/RealCredit-full.joblib';joblib.dump(head,mp);modelsha[str(mp)]=P.sha(mp)
        del X,features; gc.collect()
    blocks=defaultdict(list)
    for i,g in enumerate(groups): blocks[g].append(i)
    draws=scene_resamples([blocks[k] for k in sorted(blocks)],600,300); tables={}; fs={}; coverage={}; qs={}; churn={}
    original=R.unpack(R.read(paths['Cross']))
    for n,p in paths.items():
        rows=R.unpack(R.read(p));rank,counts,_=rank_diagnostics(gt,rows,d['dims']);tables[n]=weighted_metrics(rank,counts,[np.ones(600,int),*draws]);
        assert max(abs(tables[n][0,j]-metrics[n][k]) for j,k in enumerate(R.KEYS))<1e-12
        fs[n]=[R.metrics({ss[i]:gt[ss[i]] for i in te},{ss[i]:rows[ss[i]] for i in te})[R.KEYS[0]] for _,te in folds]
        qs[n]=np.concatenate([q(rows[s],gt[s]) for s in ss]); coverage[n]=[(qs[n]>=t).sum() for t in TS]
        churn[n]=sum(len({(b.category,b.xywh) for b in rows[s]}-{(b.category,b.xywh) for b in original[s]}) for s in ss)
    pairs={}
    for n,ref in [('Cross','V12'),*((n,ref) for n in arms for ref in ('V12','Cross')),*[('RealCredit',k) for k in ('Context','ZeroCredit','FreeSupport')]]:
        delta=100*(tables[n]-tables[ref]);pairs[n+' - '+ref]=dict(delta_pp=dict(zip(R.KEYS,delta[0])),
            ci95_pp=dict(zip(R.KEYS,np.quantile(delta[1:],[.025,.975],axis=0).T)),fold_map_pp=100*(np.array(fs[n])-fs[ref]),
            per_class_map_pp={c:100*(metrics[n]['per_class'][c]['AP50-95']-metrics[ref]['per_class'][c]['AP50-95']) for c in CLASSES},
            unique_top_hits=[int(sum((qs[n]>=t)&(qs[ref]<t))) for t in TS],lost_top_hits=[int(sum((qs[n]<t)&(qs[ref]>=t))) for t in TS])
    spent={k:int(np.any(v[:,2::3]>0,axis=1).sum()) for k,v in cache.items()}
    dump('paired.json',dict(pairs=pairs,models=modelsha,thresholds=TS,top100_coverage=coverage,new_coordinates_vs_cross=churn,target_positive=int(sum(y>0)),rows_with_contested_witness=spent,
         bootstrap='fixed OOF predictions, 364 scenes, 300 draws; not a refit or selection correction'))


if __name__=='__main__':
    phase=sys.argv[1]; process=psutil.Process(); assert process.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS
    safe_memory(); start=time.monotonic()
    with threadpool_limits(limits=2): {'build':build,'study':study}[phase]()
    assert 'torch' not in sys.modules
    dump(phase+'_execution.json',dict(seconds=time.monotonic()-start,peak_working_set=process.memory_info().peak_wset,
         platform=platform.platform(),python=sys.version,config_sha256=P.sha('r31_astra_config.json'),code_sha256=P.sha(__file__),
         numerical_thread_cap=2,data_workers=0,priority='BelowNormal',torch_imported=False))
