"""Bounded ECDet WBF additions using the existing frozen-pool implementation.

Run on TX, with the verified RPSB pool runner available in the deployed repo.
Large predictions remain remote. No model imports, GPU forwards or head fits.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import argparse, concurrent.futures as cf, copy, json, multiprocessing as mp
from pathlib import Path
import sys,time

METRICS=('mAP50-95','AP50','AP75','AP90','AP95')

def main(a):
    root=a.root.resolve();os.chdir(root);sys.path.insert(0,str(root))
    import joblib
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from research import rpsb_final60_pool as C
    from r9_cpu.d2_rt_duplicates_lib import nms
    from e05_competition_eval import CLASSES,valid_box
    from importlib.metadata import version
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    old=root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results'
    oldm=P.read(old/'manifest.json')
    recipe,_=Ev.frozen_assets(root);spec=P.read(root/'mmd_r38_r39_v16.json')
    stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
    truth,_=E.truth_inputs(root,spec,stems)
    assert len(stems)==len(set(stems))==600 and sum(map(len,truth.values()))==4028
    folds=P.read(Ev.checked(root,spec['folds']))['folds']
    fold={r['stem']:i for i,rows in enumerate(folds) for r in rows}
    records,extras=Ev.source_records(root,spec)
    for k,v in oldm['source_sha256'].items():
        assert C.sha(root/k)==v,(k,'frozen source changed')
    env={k:version(k) for k in oldm['environment']};assert env==oldm['environment']
    base=[(r['name'],Ev.load_bank(root,r,stems),float(r['weight'])) for r in records]
    native={n:Ev.load_bank(root,oldm['inputs'][n],stems) for n in ('C3','C4','Best','Final')}
    cand={}
    jr=root/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'
    for n in ('R45Final','R45Best'):
        p=jr/f'{n}-nms70.json.gz';assert C.sha(p)==oldm['inputs'][n]['cache_sha256'];cand[n]=E.unpack(P.read(p))
    run=a.input_run.resolve()
    ep=run/'final_export/final_ema_h600_raw_top300.json'
    verified=P.read(run/'final_export/final_ema_h600_score.json')
    assert verified['status']=='scored' and verified['full_h600'] and verified['images']==600
    assert C.sha(ep)==verified['raw_sha256']
    raw=P.read(ep);assert set(raw['rows'])==set(stems)
    adapted=out/'ecdet-rows.json.gz'
    bank=E.unpack(raw['rows']);E.save_bank(adapted,bank)
    bank=P.read_candidate_rows(adapted,stems)
    # Preserve the existing parent pre-NMS policy. All surviving raw Top300
    # candidates enter WBF; there is no premature Top100 cap on this stream.
    cand['ECDet']={s:nms([b for b in bank[s] if b.confidence>=.001],.7) for s in stems}
    plan={'recipe':'V38-dual22/44-control-ECDet2','ecdet_weight':2,
          'policy':'replace Final50 ECDet slot with IRX Final50; all other members, heads and postprocessing fixed',
          'ecdet_raw_sha256':C.sha(ep),'environment':env,'test1000_read':False,'head_fits':0}
    C.write(out/'plan.json',plan)
    results=P.read(out/'summary.json') if (out/'summary.json').exists() else {}
    def setup(v):
        ctx,method=C.CTX[v];cfg=recipe['contexts'][ctx];streams=list(base)
        for n,w in cfg['additions'].items():
            streams.append((n,{s:nms(native[n][s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
        assert method=='TransferExpanded'
        hrecs=spec['heads']
        heads=[joblib.load(Ev.checked(root,r)) for r in hrecs]
        C.STATE.clear();C.STATE.update(streams=streams,candidates=cand,best_weight=cfg['best_weight'],method=method,heads=heads,fold=fold,
            r6=[x[0] for x in streams].index('R6'),r7=[x[0] for x in streams].index('R7'),
            c4={s:nms(native['C4'][s],.9) for s in stems},best={s:nms(native['Best'][s],.7) for s in stems})
        return hrecs
    setup('V38')
    historical=root/'runs/ops/ecdet-closeout-fusion-20261210/results'
    frozen=P.read(historical/'summary.json')
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('fork')) as pool:
        for label,variant in (("P2E2","dual22"),("P13E2","dual44")):
            key=f"V38-{variant}-control-ECDet2"
            ref=frozen[key]
            job=copy.deepcopy(ref['job'])
            assert job["family"]==[["ECDet",2.]] and job["version"]=="V38"
            if label in results and C.sha(out/label/'predictions.json.gz')==results[label]['sha256']:
                continue
            t0=time.monotonic()
            pred=dict(pool.map(C.predict,((s,job) for s in stems),chunksize=10))
            assert set(pred)==set(stems) and all(len(v)<=100 and all(valid_box(b) for b in v) for v in pred.values())
            met=E.metrics(truth,pred)
            directory=out/label; directory.mkdir(exist_ok=True)
            p=directory/'predictions.json.gz'
            E.save_bank(p,{s:pred[s] for s in stems})
            def compact(m):
                return {**{k:100*m[k] for k in METRICS},
                        "light":100*m["per_class"]["light"]["AP50-95"]}
            prev,now=compact(ref['metrics']),compact(met)
            results[label]=dict(recipe=job,slot="ECDet weight 2 := IRX real",reference_pct=prev,
                                irx_pct=now,delta_pp={k:now[k]-prev[k] for k in prev},
                                sha256=C.sha(p),seconds=time.monotonic()-t0)
            C.write(directory/'result.json',dict(metrics=met, **results[label]))
            C.write(out/'summary.json',results)
            print(label,results[label]["delta_pp"],flush=True)
    C.write(out/'complete.json',dict(pools=results,exit_code=0,test1000_read=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--input-run',type=Path,required=True);p.add_argument('--workers',type=int,default=2);main(p.parse_args())
