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
    oldm=P.read(old/'manifest.json');summary=P.read(old/'summary.json')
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
    cand={'C3':{s:nms(native['C3'][s],.7) for s in stems}}
    for n in ('RGB','RPSB'):
        rec=oldm['inputs'][n];p=Ev.checked(root,rec);bank=P.read_candidate_rows(p,stems)
        cand[n]={s:nms([b for b in bank[s] if b.confidence>=.001],.7) for s in stems}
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
    np=run/'final_export/final_ema_h600_nms70_top100.json'
    assert C.sha(np)==verified['nms_sha256'];cand['ECDetNMS100']=E.unpack(P.read(np)['rows'])
    adapt=P.read(root/'runs/ops/r44-production/adaptation/report.json')
    plan={'recipe':'V37-dual22-familyRGB4-ECDet2','ecdet_weight':2,
          'policy':'replace Final50 ECDet slot with Final150; all other members, heads and postprocessing fixed',
          'ecdet_raw_sha256':C.sha(ep),'environment':env,'test1000_read':False,'head_fits':0}
    C.write(out/'plan.json',plan)
    results=P.read(out/'summary.json') if (out/'summary.json').exists() else {}
    def setup(v):
        ctx,method=C.CTX[v];cfg=recipe['contexts'][ctx];streams=list(base)
        for n,w in cfg['additions'].items():
            streams.append((n,{s:nms(native[n][s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
        hrecs=spec['heads'] if method=='TransferExpanded' else sorted([r for r in adapt['oof_models'] if r.get('context')==ctx],key=lambda r:r['held_fold'])
        heads=[joblib.load(Ev.checked(root,r)) for r in hrecs]
        C.STATE.clear();C.STATE.update(streams=streams,candidates=cand,best_weight=cfg['best_weight'],method=method,heads=heads,fold=fold,
            r6=[x[0] for x in streams].index('R6'),r7=[x[0] for x in streams].index('R7'),
            c4={s:nms(native['C4'][s],.9) for s in stems},best={s:nms(native['Best'][s],.7) for s in stems})
        return hrecs
    def execute(jobs):
        for v in C.CTX:
            group=[j for j in jobs if j['version']==v]
            if not group:continue
            hrecs=setup(v)
            with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('fork')) as pool:
                for job in group:
                    name=job['id'];d=out/name
                    if name in results:
                        assert C.sha(d/'predictions.json.gz')==results[name]['prediction_sha256'];continue
                    d.mkdir(parents=True,exist_ok=True);t=time.monotonic()
                    if job['kind']=='reused-control':
                        oldid=job['baseline'];prev=summary[oldid];p=old/oldid/'predictions.json.gz'
                        assert C.sha(p)==prev['prediction_sha256'] and prev['exit_code']==0
                        pred=E.unpack(P.read(p));assert set(pred)==set(stems)
                        replay=dict(pool.map(C.predict,((s,job) for s in stems[:8])))
                        assert all(replay[s]==pred[s] for s in replay),(name,'baseline replay mismatch')
                        met=prev['metrics'];reused=str(p)
                    else:
                        pred=dict(pool.map(C.predict,((s,job) for s in stems),chunksize=10))
                        met=E.metrics(truth,pred);reused=None
                    assert set(pred)==set(stems) and all(len(rows)<=100 and all(valid_box(b) for b in rows) for rows in pred.values())
                    E.save_bank(d/'predictions.json.gz',{s:pred[s] for s in stems})
                    ctrl=results.get(job.get('baseline',''))
                    delta=None if job['kind']=='reused-control' else {m:100*(met[m]-ctrl['metrics'][m]) for m in METRICS}
                    r={'job':job,'metrics':met,'delta_pp':delta,'prediction_sha256':C.sha(d/'predictions.json.gz'),
                       'head_sha256':[h['sha256'] for h in hrecs],'seconds':time.monotonic()-t,'reused_from':reused,'exit_code':0,
                       'wbf_total_weight':sum(x[2] for x in C.STATE['streams'])+sum(w for _,w in job['r45'])+sum(w for _,w in job['family'])-(4 if job['replace_c3'] else 0)}
                    C.write(d/'result.json',r);results[name]=r;C.write(out/'summary.json',results)
                    print(name,round(100*met['mAP50-95'],6),delta,round(r['seconds'],1),flush=True)
    oldid='V37-dual22-familyRGB4'
    j=copy.deepcopy(summary[oldid]['job'])
    j.update(id=oldid,baseline=oldid,kind='reused-control')
    candidate=copy.deepcopy(j)
    candidate.update(id=oldid+'-ECDet2',kind='frozen-ecdet-slot')
    candidate['family'].append(['ECDet',2.])
    execute([j,candidate])
    historical=P.read(root/'runs/ops/ecdet-closeout-fusion-20261210/results'/candidate['id']/'result.json')
    current=results[candidate['id']]
    C.write(out/'complete.json',{'exit_code':0,'recipe':candidate,
        'metrics':current['metrics'],'delta_vs_pool_without_ecdet_pp':current['delta_pp'],
        'delta_vs_ecdet_final50_pp':{m:100*(current['metrics'][m]-historical['metrics'][m]) for m in METRICS},
        'selection_note':'one frozen V37 recipe, ECDet weight2 slot replaced; no weight/threshold search',
        'test1000_read':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--input-run',type=Path,required=True);p.add_argument('--workers',type=int,default=2);main(p.parse_args())
