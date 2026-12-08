"""R32 H600 study, one below-normal Windows CPU process. Inputs are read-only."""
import os
import sys
from pathlib import Path

if os.name != 'nt' or not __debug__:
    raise RuntimeError('Windows with assertions required')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '2'

import gc
import time
from collections import defaultdict
from importlib.metadata import version
import psutil
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits, threadpool_info
import r31_astra as H
from r31_astra import P, R, Box, CLASSES, CUTOFF, valid_box, fuse, submit, scene_resamples, weighted_metrics, rank_diagnostics

OUT = Path('runs/research/mmd-r32-astra/study')
CFG = R.read('r32_astra_config.json')
E = None


def require_hash(path, expected):
    actual = P.sha(path)
    if actual != expected:
        raise ValueError(f'SHA256 mismatch: {path} expected={expected} actual={actual}')
    return actual


def dump(name, value):
    p = E / name
    assert not p.exists(), p
    R.save(p, value)


def checked_rows(path, expected):
    require_hash(path, expected)
    return R.unpack(R.read(path))


def reference(name):
    return checked_rows(H.OUT/'predictions'/(name+'.json.gz'), CFG['references'][name])


def witness_inputs(ss):
    result = []; records = {}
    for key in ('R6', 'R7'):
        name, h, cp = H.CFG['sources'][key]
        p = H.OUT/'input'/(name+'.json.gz'); report = R.read(H.E/'inputs'/(key+'.json'))
        require_hash(p, h); require_hash(p.with_suffix(''), report['sidecar_sha256'])
        assert report['candidate_sha256']==h and report['checkpoint_sha256']==cp and report['ir_override']=='none'
        assert report['holdout_sha256']=='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
        assert report['train_holdout_disjoint']['overlap']==0 and report['image_count']==600
        result.append(P.read_candidate_rows(p, ss)); records[key] = report
    return result, records


def pretop(fused):
    return sorted((b for b in fused if b.confidence>CUTOFF and valid_box(b)), key=lambda b:-b.confidence)[:200]


def features(rows, nms_r6, nms_r7):
    """Production interface: R31 context + per-source credit on ALREADY NMS70 witnesses."""
    if not rows:
        return np.empty((0,32), np.float32)
    x = np.column_stack([H.context(rows), H.credit(rows,nms_r6), H.credit(rows,nms_r7)]).astype('float32')
    assert x.shape==(len(rows),32) and np.isfinite(x).all()
    return x


def rerank(rows, utility):
    assert len(rows)==len(utility) and np.isfinite(utility).all()
    return submit([Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(u,.001,1)))) for b,u in zip(rows,utility)],0)


def score(name, gt, rows):
    m = R.metrics(gt,rows); path = E.parent/'predictions'/(name+'.json.gz')
    assert not path.exists(); R.cache(path,rows)
    rec = dict(metrics=m, rows=sum(map(len,rows.values())), prediction_path=str(path), prediction_sha256=P.sha(path))
    dump('scores/'+name+'.json',rec)
    print(name, ' '.join(f'{k}={m[k]*100:.7f}' for k in R.KEYS), flush=True)
    return m


def folds(d):
    ss=d['stems']; scene=R.read(d['index']['h600']['scene_groups']['path'])['scene_groups']; groups=np.array([scene[s] for s in ss]); assert len(set(groups))==364
    splits=list(GroupKFold(5).split(ss,groups=groups)); recorded=R.read(H.E/'split.json')['folds']
    foldid=np.full(len(ss),-1)
    for j,(tr,te) in enumerate(splits):
        assert set(groups[tr]).isdisjoint(groups[te]) and [dict(stem=ss[i],scene=groups[i]) for i in te]==recorded[j]
        foldid[te]=j
    assert min(foldid)==0
    return foldid,groups


def fit_oof(pool, ss, gt, foldid, nms, name, transfer=False):
    x=np.vstack([features(pool[s],nms[0][s],nms[1][s]) for s in ss]); y=np.concatenate([H.target(pool[s],gt[s]) for s in ss]); counts=[len(pool[s]) for s in ss]; rowfold=np.repeat(foldid, counts)
    yp={name:np.full(len(y),np.nan)}; hashes={}; old=R.read(H.E/'paired.json')['models']
    if transfer: yp[name+'-transfer']=np.full(len(y),np.nan)
    for j in range(5):
        te=rowfold==j
        head=HistGradientBoostingRegressor(**H.CFG['head']).fit(x[~te],y[~te]); yp[name][te]=head.predict(x[te]); mp=E.parent/'heads'/f'{name}-{j}.joblib'; mp.parent.mkdir(exist_ok=True); assert not mp.exists(); joblib.dump(head,mp); hashes[str(mp)]=P.sha(mp)
        if transfer:
            mp=H.OUT/'models'/f'RealCredit-{j}.joblib'; hashes[str(mp)]=require_hash(mp,old[str(mp)]); yp[name+'-transfer'][te]=joblib.load(mp).predict(x[te])
    ix=np.cumsum([0,*counts]); results={}
    for k, vec in yp.items():
        assert np.isfinite(vec).all(); results[k]={s:rerank(pool[s],vec[ix[i]:ix[i+1]]) for i,s in enumerate(ss)}
    dump('training/'+name+'.json',dict(rows=len(y),nonzero_target=int(np.sum(y>0)),features=x.shape[1],models=hashes,fold_manifest=CFG['r31_split'],params=H.CFG['head'],full_head_used=False))
    if transfer:
        # A later deploy phase may use this frozen matrix only to fit the single selected head; no predictions.
        p=E.parent/'features'/(name+'.npz'); p.parent.mkdir(exist_ok=True); assert not p.exists(); np.savez_compressed(p,x=x,y=y); dump('fit-input/'+name+'.json',dict(path=str(p),sha256=P.sha(p)))
    return results


def summary(d, groups, foldid, names, pairs):
    ss=d['stems']; gt=d['truth']; blocks=defaultdict(list)
    for i,g in enumerate(groups): blocks[g].append(i)
    draws=scene_resamples([blocks[k] for k in sorted(blocks)],len(ss),300)
    tables={}; fold={}; qs={}; mm={}; coverage={}; thresholds=H.TS
    for n in names:
        if n in CFG['references']:
            rows=reference(n); rec=R.read(H.E/'scores'/(n+'.json')); assert rec['prediction_sha256']==CFG['references'][n]
        else:
            rec=R.read(E/'scores'/(n+'.json')); rows=checked_rows(rec['prediction_path'],rec['prediction_sha256'])
        assert list(rows)==ss; mm[n]=rec['metrics']; rank,counts,_=rank_diagnostics(gt,rows,d['dims']); tables[n]=weighted_metrics(rank,counts,[np.ones(len(ss),int),*draws]); assert max(abs(tables[n][0,j]-mm[n][k]) for j,k in enumerate(R.KEYS))<1e-12
        fold[n]=np.array([R.metrics({s:gt[s] for i,s in enumerate(ss) if foldid[i]==f},{s:rows[s] for i,s in enumerate(ss) if foldid[i]==f})[R.KEYS[0]] for f in range(5)])
        qs[n]=np.concatenate([H.q(rows[s],gt[s]) for s in ss]); coverage[n]=[int(sum(qs[n]>=t)) for t in thresholds]
    diffs={}
    for n,ref in pairs:
        delta=100*(tables[n]-tables[ref]); diffs[n+' - '+ref]=dict(delta_pp=dict(zip(R.KEYS,delta[0])),ci95_pp=dict(zip(R.KEYS,np.quantile(delta[1:],[.025,.975],axis=0).T)),fold_map_pp=100*(fold[n]-fold[ref]),per_class_map_pp={c:100*(mm[n]['per_class'][c]['AP50-95']-mm[ref]['per_class'][c]['AP50-95']) for c in CLASSES},gained=[int(sum((qs[n]>=t)&(qs[ref]<t))) for t in thresholds],lost=[int(sum((qs[n]<t)&(qs[ref]>=t))) for t in thresholds])
    dump('paired.json',dict(pairs=diffs,top100_coverage=coverage,thresholds=thresholds,absolute={n:{k:mm[n][k] for k in R.KEYS} for n in names},scenes=len(blocks),repeats=len(draws),seed=20261124,identity_replay_tolerance=1e-12))
    return qs


def base():
    H.safe_memory(); d=R.load(); ss=d['stems']; gt=d['truth']; del d['banks']['B']; a=R.read(H.E/'build.json'); assert P.sha(R.INDEX)==a['index_sha256']; assert len(ss)==600
    names, weights=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); weights+=[4]; assert names+['FullLocal-A']==a['names'] and weights==a['weights']
    require_hash(H.CFG['v12_recipe'],H.CFG['v12_recipe_sha256']); local=checked_rows(H.CFG['enhanced'],H.CFG['enhanced_sha256']); assert set(local)==set(ss)
    return d,ss,gt,names,weights,local


def base_per(d,s,names,local):
    return [R.nms(d['banks'][n][s],.7) if n=='F' else d['banks'][n][s] for n in names]+[local[s]]


def c_study():
    d,ss,gt,names,weights,local=base(); saved=reference('V12'); pool={}
    for i,s in enumerate(ss):
        if i%50==0: H.safe_memory()
        pool[s]=pretop(fuse(base_per(d,s,names,local),.75,weights)); assert submit(pool[s],0)==saved[s]
    del d['banks'],local,saved; gc.collect()
    raw,records=witness_inputs(ss); nms=[{s:R.nms(b[s],.7) for s in ss} for b in raw]; del raw; gc.collect()
    fid,groups=folds(d); out=fit_oof(pool,ss,gt,fid,nms,'C'); score('C',gt,out['C']); del out,pool,nms; gc.collect()
    dump('inputs.json',dict(verified=records,v12_equals_saved_top100_all_600=True,enhanced_sha256=H.CFG['enhanced_sha256'],v12_recipe=H.CFG['v12_recipe_sha256']))
    summary(d,groups,fid,['V12','Cross','C','RealCredit'],[('C','V12'),('C','Cross'),('RealCredit','C'),('RealCredit','V12'),('RealCredit','Cross'),('Cross','V12')])


def main():
    global E
    phase,attempt=sys.argv[1:3]; assert attempt.isalnum() and phase in ('c','x','deploy')
    E=OUT/(phase+'-'+attempt)/'evidence'; E.mkdir(parents=True,exist_ok=False)
    proc=psutil.Process(); assert proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS; start=time.monotonic()
    for k,p in [('code',Path('r31_astra.py')),('config',Path('r31_astra_config.json')),('split',H.E/'split.json'),('build',H.E/'build.json'),('paired',H.E/'paired.json')]: require_hash(p,CFG['r31_'+k])
    with threadpool_limits(limits=2):
        assert all(v['num_threads']<=2 for v in threadpool_info()); H.safe_memory()
        if phase=='c': c_study()
        else:
            import r32_astra_x as X
            X.run(sys.modules[__name__],phase,sys.argv[3:])
        assert 'torch' not in sys.modules
        dump('execution.json', dict(seconds=time.monotonic()-start,priority='BelowNormal',workers=0,cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],torch_imported=False,peak_working_set=proc.memory_info().peak_wset,threads=threadpool_info(),python=sys.version,versions={k:version(k) for k in ('numpy','scikit-learn','joblib','ensemble-boxes')},code_sha256=P.sha(__file__),config_sha256=P.sha('r32_astra_config.json'),x_code_sha256=P.sha('r32_astra_x.py') if phase!='c' else None))


if __name__=='__main__':
    main()
