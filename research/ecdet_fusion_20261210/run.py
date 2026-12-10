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
    run=root/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a'
    verified=P.read(out.parent/'closeout.json')
    assert verified['status']=='verified'
    ep=run/'final_export/final_ema_h600_raw_top300.json'
    assert C.sha(ep)==verified['score']['raw_sha256']
    raw=P.read(ep);assert set(raw['rows'])==set(stems)
    adapted=out/'ecdet-rows.json.gz'
    bank=E.unpack(raw['rows']);E.save_bank(adapted,bank)
    bank=P.read_candidate_rows(adapted,stems)
    # Preserve the existing parent pre-NMS policy. All surviving raw Top300
    # candidates enter WBF; there is no premature Top100 cap on this stream.
    cand['ECDet']={s:nms([b for b in bank[s] if b.confidence>=.001],.7) for s in stems}
    np=run/'final_export/final_ema_h600_nms70_top100.json'
    assert C.sha(np)==verified['score']['nms_sha256'];cand['ECDetNMS100']=E.unpack(P.read(np)['rows'])
    adapt=P.read(root/'runs/ops/r44-production/adaptation/report.json')
    # Four bare pools, four joint endpoints, all five online-60.4 proxies,
    # and three already completed high-value Final60 joint recipes.
    ids=[f'{v}-none-control' for v in C.CTX]+[f'{v}-dual22-control' for v in C.CTX]
    ids += ['V36-Final4-control','V36-Best4-control','V38-dual44-control','V35-tau05-control',
            'V36-Best4-addDual11','V37-dual22-familyRGB4','V36-dual22-addRGB2']
    plan={'screen_weight':2,'screen_baselines':ids,'refine':'top 2 positive baselines by absolute mAP, weights 1 and 4; no refinement when screen gain <=0',
          'controls':'reuse matching SHA-verified completed banks, replay first 8 H600 images exactly',
          'replacement':'best positive context: replace R45 total budget4 with ECDet4; compare add4',
          'nms_control':'best positive context only: existing NMS70 Top100 candidate instead of untruncated parent-NMS70 raw Top300',
          'stability':'top 2 positive contexts, scene-paired bootstrap; descriptive after selection',
          'old_manifest_sha256':C.sha(old/'manifest.json'),'old_summary_sha256':C.sha(old/'summary.json'),
          'ecdet_raw_sha256':C.sha(ep),'ecdet_nms_sha256':C.sha(np),'environment':env,
          'source_sha256':{k:C.sha(root/k) for k in oldm['source_sha256']},'runner_sha256':C.sha(__file__),
          'gpu_forwards':0,'test_reads':0,'head_fits':0,'classes':list(CLASSES)}
    if (out/'plan.json').exists():assert P.read(out/'plan.json')==plan,'resume identity changed'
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
    screen=[]
    for oldid in ids:
        j=copy.deepcopy(summary[oldid]['job']);j.update(id=oldid,baseline=oldid,kind='reused-control');screen.append(j)
        j=copy.deepcopy(j);j.update(id=oldid+'-ECDet2',kind='ecdet-add');j['family'].append(['ECDet',2.]);screen.append(j)
    execute(screen)
    positive=sorted([r for k,r in results.items() if k.endswith('-ECDet2') and r['delta_pp']['mAP50-95']>0],key=lambda r:-r['metrics']['mAP50-95'])[:2]
    refine=[]
    for r in positive:
        for w in (1.,4.):
            j=copy.deepcopy(r['job']);j['id']=j['baseline']+f'-ECDet{int(w)}';j['family'][-1]=['ECDet',w];refine.append(j)
    if positive:
        j=copy.deepcopy(positive[0]['job']);j['id']=j['baseline']+'-ECDetNMS100_2';j['family'][-1]=['ECDetNMS100',2.];refine.append(j)
        j=copy.deepcopy(positive[0]['job'])
        if sum(w for _,w in j['r45'])==4:
            j['r45']=[];j['family'][-1]=['ECDet',4.];j.update(id=j['baseline']+'-replaceR45_ECDet4',kind='equal-budget-replacement');refine.append(j)
    C.write(out/'refinement_plan.json',refine);execute(refine)
    C.write(out/'complete.json',{'exit_code':0,'groups':len(results),'screen_pairs':len(ids),'refinement_groups':len(refine)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);main(p.parse_args())
