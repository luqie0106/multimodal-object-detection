"""Run from the TX MMD root with the existing production CPU environment."""
import argparse,json,multiprocessing as mp,os,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
root=Path.cwd()
run=Path(__file__).resolve().parent
ops=root/'runs/ops'
sys.path[:0]=[str(ops/'frozen-inference-20261211/source'),str(root),str(ops/'spatial-edge-20261207/inputs/source')]
import numpy as np
import replay as R,flip_rules as K
from dfine_bootstrap import Prepared
from postproc_eval import submit
from e05_competition_eval import iou
close=ops/'ecdet-closeout-fusion-20261210'
archive=root/'runs/archive/autodl-teammate'
ec=root/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a'
long=root/'runs/research/ecdet_long_20261211/formal150-20261211a'
rf=root/'runs/research/rf_medium_lowenc_20261211'
keys=['mAP50-95','AP50','AP75','AP90','AP95']
def write(p,z):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix('.tmp');q.write_text(json.dumps(z,indent=1,allow_nan=False));q.replace(p)
def predict(s):
    return s,R.trace(d,s,streams,job)['final']
def metrics(bank):
    v=E.metrics(truth,bank)
    return {k:100*v[k] for k in keys}
def boot(bank,key):
    path=run/(key+'.npy')
    if path.exists():return np.load(path)
    prep=Prepared(bank,truth,stems)
    vals=np.array([prep.evaluate(w).mean()*100 for w in draws])
    np.save(path,vals)
    return vals
def compare(bank,ref,key):
    m=metrics(bank);base=metrics(ref)
    diff=boot(bank,arm+'-'+key)-boot(ref,key)
    return dict(ap=m,base=base,delta_pp={k:m[k]-base[k] for k in keys},ci95=np.percentile(diff,[2.5,97.5]).tolist())
def attribution(bank):
    best=[];ranks=[];tp=fp=0
    for s in stems:
        gt=truth[s];used=set()
        for g in gt:
            pairs=[(i+1,iou(b.xyxy,g.xyxy)) for i,b in enumerate(bank[s]) if b.category==g.category]
            best.append(max((v for _,v in pairs),default=0))
            ranks.append(min((i for i,v in pairs if v>=.75),default=101))
        for b in bank[s][:10]:
            v,i=max(((iou(b.xyxy,g.xyxy),i) for i,g in enumerate(gt) if i not in used and b.category==g.category),default=(0,None))
            if v>=.75:used.add(i);tp+=1
            else:fp+=1
    x=np.array(best)
    return dict(gt=len(x),mean_best_iou=x.mean(),coverage={str(t):int((x>=t).sum()) for t in (.5,.75,.9,.95)},
        covered75_top10=int((np.array(ranks)<=10).sum()),top10_tp75=tp,top10_fp75=fp),x
def execute(name):
    global streams,job,arm
    arm=name
    out=run/arm;out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    start=time.time();res={}
    if arm=='ecdiag':
        xs=[]
        for tag,t in [('50',ec),('150',long)]:
            bank=E.unpack(P.read(t/'final_export/final_ema_h600_nms70_top100.json')['rows'])
            res[tag],x=attribution({s:sorted(bank[s],key=lambda b:-b.confidence) for s in stems});xs.append(x)
        for t in (.75,.95):
            res[str(t)]=dict(gained=int(((xs[1]>=t)&(xs[0]<t)).sum()),lost=int(((xs[0]>=t)&(xs[1]<t)).sum()))
        res['v37_delta_pp']=P.read(long/'fixed_pool/complete.json')['delta_vs_ecdet_final50_pp']
        write(out/'result.json',res);print(res,flush=True);return
    isrf=arm.startswith('rf')
    isec=arm.startswith('ec')
    d['native']['C4']=baseline
    if isrf:
        path=(root/'runs/val/mmd-r12-rf-native/job-20261128-212135/result' if arm=='rf50' else rf/'epoch50')/'candidates.json.gz'
        bank=P.read_candidate_rows(path,stems)
        bank={s:nms(bank[s],.7) for s in stems}
        res['single']=P.read(rf/'fixed_pool/single.json')['endpoints']['R12-e50' if arm=='rf50' else 'lowenc-e50']['metrics']['mAP50-95']*100
    elif isec:
        raw=E.unpack(P.read(long/'final_export/final_ema_h600_raw_top300.json')['rows'] if arm=='ec150' else P.read(out/'candidates.json.gz'))
        cand={s:nms([b for b in raw[s] if b.confidence>=.001],.7) for s in stems}
        ref=E.unpack(P.read(ec/'final_export/final_ema_h600_nms70_top100.json')['rows'])
        if arm=='ec150':
            res['single']={k:100*v for k,v in P.read(long/'complete.json')['single_model'].items() if k in keys}
        else:
            primary=E.unpack(P.read(out/'nms70.json.gz'))
            res['single']=compare({s:primary[s] for s in ref},ref,'ec50')
        d['cand']['ECDet']=cand
    else:
        path=archive/'c4-final120-77f7fd4/Final120-H600/candidates.json.gz' if arm=='E120' else out/'candidates.json.gz'
        bank=E.unpack(P.read(path));assert set(bank)==set(stems)
        d['native']['C4']=bank
        for tag,fn in [('nms70',lambda bs:submit(nms(bs,.7),0)),('raw',lambda bs:submit(bs,0))]:
            res[tag]=compare({s:fn(bank[s]) for s in stems},{s:fn(baseline[s]) for s in stems},'E100-'+tag)
    write(out/'single.json',res);print(arm,res,flush=True)
    if slim:
        res['score_seconds']=time.time()-start
        write(out/'diagnostic.json',res)
        return
    for label,cid in K.CONTEXTS.items():
        for flip in ([False,True] if isrf else [False]):
            d['original_job']=summary[cid]['job']
            streams,job=R.streams(d,flip)
            if isrf:
                assert [w for n,b,w in streams if n=='RF-native-Final']==[4]
                streams=[(n,bank if n=='RF-native-Final' else b,w) for n,b,w in streams]
            ctrl=ops/f'flip-tta-20261211/h600/{label}-hflip/predictions.json.gz' if flip else close/f'results/{cid}/predictions.json.gz'
            key=label+('-hflip' if flip else '')
            path=out/(key+'.json.gz')
            if not path.exists() and not isrf:
                pred=dict(map(predict,stems))
                E.save_bank(path,pred)
            elif not path.exists():
                with mp.get_context('fork').Pool(3) as pool:
                    pred=dict(pool.map(predict,stems,chunksize=8))
                E.save_bank(path,pred)
            else:pred=E.unpack(P.read(path))
            res[key]=compare(pred,E.unpack(P.read(ctrl)),key)
            print(arm,key,res[key],flush=True)
            write(out/'progress.json',res)
    res['score_seconds']=time.time()-start
    write(out/'result.json',res)
if __name__=='__main__':
    slim='--single' in sys.argv
    if slim:
        sys.argv.remove('--single')
        import r15_score as P,r38_r39_evaluate as E
        from research.r45 import evaluate as Ev
        from r9_cpu.d2_rt_duplicates_lib import nms
        spec=P.read(root/'mmd_r38_r39_v16.json')
        stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
        truth,_=E.truth_inputs(root,spec,stems)
        baseline=E.unpack(P.read(root/'runs/incoming/r43-c4/endpoint/candidates.json.gz'))
        d=dict(native={},cand={},folds=P.read(Ev.checked(root,spec['folds']))['folds'])
    else:
        d=R.load(argparse.Namespace(root=root,out=run/('inputs-'+sys.argv[1]),views=ops/'flip-tta-20261211/views',closeout=close))
        P,E,stems,truth,nms=[d[k] for k in ('P','E','stems','truth','nms')]
        baseline=d['native']['C4'];summary=P.read(close/'results/summary.json')
    scene={r['stem']:r['scene'] for rows in d['folds'] for r in rows}
    scenes=sorted(set(scene.values()));sid=[scenes.index(scene[s]) for s in stems]
    draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
    for name in sys.argv[1:]:execute(name)
