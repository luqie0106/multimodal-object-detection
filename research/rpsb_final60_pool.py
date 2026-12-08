"""Bounded H600 cached-parent study; no detector forwards or Test1000 reads.

Use the previously accepted Linux production venv. Replay all four frozen
baselines and all sixteen R45 core recipes, then test declared C3-family
substitutions/additions in twelve representative contexts. OOF heads stay frozen.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STATE = {}
R45 = {'none': [], 'Final4': [('R45Final',4.)], 'Best4': [('R45Best',4.)],
       'dual22': [('R45Final',2.),('R45Best',2.)], 'dual44': [('R45Final',4.),('R45Best',4.)]}
CTX = {'V35':('V30','ExpandedContext'),'V36':('V32','TransferExpanded'),
       'V37':('V32','ExpandedContext'),'V38':('V28','TransferExpanded')}
REF = {'V35':.59807044,'V36':.59983360,'V37':.59947048,'V38':.60025514}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def write(p,v):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp'); t.write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False)+'\n'); t.replace(p)

def predict(task):
    stem, job = task
    from postproc_eval import fuse
    from research.r44_production.fusion import make_pool,rerank_pool
    from e05_competition_eval import Box
    st=STATE; per=[]; ww=[]
    for name,bank,w in st['streams']:
        if name=='C3' and job['replace_c3']:
            for n,weight in job['family']:
                per.append(st['candidates'][n][stem]); ww.append(weight)
        else: per.append(bank[stem]); ww.append(w)
    for n,w in job['r45']:
        per.append(st['candidates'][n][stem]); ww.append(w)
    if not job['replace_c3']:
        for n,w in job['family']:
            per.append(st['candidates'][n][stem]); ww.append(w)
    if job['tau']==.001: fused=fuse(per,.75,ww)
    else:
        from ensemble_boxes import weighted_boxes_fusion
        xy=[[[min(max(float(v),0.),1.) for v in b.xyxy] for b in rows] for rows in per]
        bb,ss,cc=weighted_boxes_fusion(xy,[[b.confidence for b in r] for r in per],
            [[b.category for b in r] for r in per],weights=ww,iou_thr=.75,skip_box_thr=job['tau'])
        fused=[Box(int(c),((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),min(float(s),1.))
               for (x1,y1,x2,y2),s,c in zip(bb,ss,cc)]
    pool,kinds=make_pool(fused,st['c4'][stem],st['best'][stem],sum(ww),st['best_weight'])
    return stem,rerank_pool(pool,per[st['r6']],per[st['r7']],kinds,
                           st['heads'][st['fold'][stem]],st['method'])

def jobs_for(v):
    out=[]
    for r,adds in R45.items():
        out.append(dict(id=f'{v}-{r}-control',version=v,r45=adds,tau=.001,family=[],replace_c3=False,kind='frozen-control'))
    # All original bases + all dual22 bases, plus the remaining online-60.4
    # composition types. Online values only identify already frozen controls.
    extra=['none','dual22']+({'V35':['tau05'],'V36':['Final4','Best4'],'V38':['dual44']}.get(v,[]))
    for r in extra:
        adds=R45['dual22' if r=='tau05' else r]; tau=.05 if r=='tau05' else .001
        if r=='tau05': out.append(dict(id=f'{v}-{r}-control',version=v,r45=adds,tau=tau,family=[],replace_c3=False,kind='frozen-control'))
        variants=[('addRGB2',[('RGB',2.)],False),('addRPSB2',[('RPSB',2.)],False),
                  ('addDual11',[('RGB',1.),('RPSB',1.)],False)]
        variants += [('familyRGB4',[('RGB',4.)],v=='V38'),('familyRPSB4',[('RPSB',4.)],v=='V38'),
                     ('familyDual22',[('RGB',2.),('RPSB',2.)],v=='V38'),
                     ('familyTrio211',[('C3',2.),('RGB',1.),('RPSB',1.)],v=='V38')]
        if v!='V38': variants += [('familyC3_4',[('C3',4.)],False)]
        for label,fam,repl in variants:
            out.append(dict(id=f'{v}-{r}-{label}',version=v,r45=adds,tau=tau,family=fam,replace_c3=repl,
                            kind='fixed-family4-replacement' if repl else 'additional-family-budget',
                            control=f'{v}-{r}-control'))
    return out

def main(a):
    import joblib,numpy as np
    from importlib.metadata import version
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from r9_cpu.d2_rt_duplicates_lib import nms
    from e05_competition_eval import CLASSES,valid_box
    from threadpoolctl import threadpool_limits
    root=a.root.resolve(); os.chdir(root); threadpool_limits(limits=1)
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    recipe,seal=Ev.frozen_assets(root); spec=P.read(root/'mmd_r38_r39_v16.json')
    stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
    assert len(stems)==len(set(stems))==600
    truth,_=E.truth_inputs(root,spec,stems)
    folds=P.read(Ev.checked(root,spec['folds']))['folds']
    fold={r['stem']:i for i,rows in enumerate(folds) for r in rows}
    assert set(fold)==set(stems)
    records,extras=Ev.source_records(root,spec)
    desc={r['name']:r for r in P.read(root/'research/round8/box_inputs.json')['banks']}
    c3={'name':'C3','path':'runs/ops/r38-c3/endpoint/candidates.json.gz',
        'sha256':'168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc'}
    native_records={**extras,'Final':desc['Final'],'C3':c3}
    identities={r['name']:dict(r) for r in records}
    identities.update(native_records)
    base=[(r['name'],Ev.load_bank(root,r,stems),float(r['weight'])) for r in records]
    native={n:Ev.load_bank(root,r,stems) for n,r in native_records.items()}
    cand={'C3':{s:nms(native['C3'][s],.7) for s in stems}}
    for name,arm in [('RGB','rgb'),('RPSB','rpsb')]:
        d=root/f'runs/ops/rpsb-train-20261208/post-{arm}/current/export/real'
        rep=P.read(d/'report.json'); p=d/'candidates.json.gz'
        assert rep['split']=='H600' and rep['images']==600 and rep['arm']==arm and rep['ir_mode']=='real'
        assert rep['h600_training_overlap'] is False and rep['selection']=='fixed Final60 EMA, no H600 best selection'
        assert rep['candidate_contract']['coordinates']=='clipped-original-normalized-cxcywh'
        assert rep['candidate_contract']['nms'] is False and rep['candidate_contract']['input_size']==[1024,1024]
        assert rep['classes']==list(CLASSES) and len(rep['image_stems'])==600 and set(rep['image_stems'])==set(stems)
        assert sha(p)==rep['candidate_sha256']
        train=root/f'runs/ops/rpsb-train-20261208/{arm}-60'
        complete=P.read(train/'complete.json')
        assert sha(train/'complete.json')==rep['complete_sha256']
        assert complete['exit_code']==0 and complete['run_iter']==complete['ema_updates']==42000
        assert complete['final_ema_sha256']==rep['final_ema_sha256']
        bank=P.read_candidate_rows(p,stems)
        cand[name]={s:nms([b for b in bank[s] if b.confidence>=.001],.7) for s in stems}
        identities[name]={'path':str(p),'sha256':sha(p),'report_sha256':sha(d/'report.json'),
                          'checkpoint_sha256':rep['final_ema_sha256']}
        del bank
    jr=root/'runs/ops/r45-joint-production-20261207/attempt-02'
    plan=P.read(jr/'src/plan.json')
    for name in ('R45Final','R45Best'):
        d=jr/'results/prepared'; p=d/f'{name}-nms70.json.gz'; rec=P.read(d/f'{name}-nms70.json.receipt.json')
        assert rec['cache_sha256']==sha(p) and rec['source_sha256']==plan['assets'][name]['sha256']
        assert rec['nms_iou']==.7 and rec['score_floor']==.001 and rec['full_r45_contract_validated'] is True
        Ev.checked(root,plan['assets'][name]); Ev.checked(root,plan['assets'][name]['report'])
        cand[name]=E.unpack(P.read(p)); identities[name]=rec
    adapt=P.read(root/'runs/ops/r44-production/adaptation/report.json')
    # Canonical JSON containers make persisted recipes identical on resume.
    jobs=json.loads(json.dumps([j for v in CTX for j in jobs_for(v)]))
    manifest={'jobs':jobs,'inputs':identities,'source_sha256':{p:sha(root/p) for p in (
        'research/rpsb_final60_pool.py','research/r44_production/recipes.json','research/r44_production/fusion.py',
        'research/r45/evaluate.py','postproc_eval.py','r38_r39_credit.py','r38_r39_evaluate.py','e05_competition_eval.py')},
        'environment':{k:version(k) for k in ('numpy','scikit-learn','ensemble-boxes','numba','scipy','joblib')},
        'python':sys.executable,'workers':a.workers,'gpu_forwards':0,'test_reads':0,'head_fits':0,
        'protocol':{'split':'H600 no-Full proxy','heads':'frozen scene OOF','parent_nms':.7,'wbf_iou':.75,
                    'wbf_conf':'avg default','quality_nms':.9,'top100':True}}
    mh=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    reuse=None
    if a.reuse_results:
        reuse=a.reuse_results.resolve(); old_manifest=P.read(reuse/'manifest.json')
        def invariant(m):
            m=json.loads(json.dumps(m)); m.pop('workers',None)
            m['source_sha256'].pop('research/rpsb_final60_pool.py',None)
            return m
        assert invariant(old_manifest)==invariant(manifest),'Reusable experiment inputs/protocol differ'
        write(out/'reuse.json',{'from':str(reuse),'old_manifest_sha256':sha(reuse/'manifest.json'),
            'new_manifest_sha256':mh,'reason':'Only historical replay validation changed; prediction algorithm unchanged. Reuse saved banks; never redo WBF.'})
    if (out/'manifest.json').exists():
        assert P.read(out/'manifest.json')==manifest,'Resume manifest mismatch'
    else: write(out/'manifest.json',manifest)
    results={}
    for v,(ctx,method) in CTX.items():
        cfg=recipe['contexts'][ctx]; streams=list(base)
        for n,w in cfg['additions'].items():
            streams.append((n,{s:nms(native[n][s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
        assert len(streams)==cfg['streams']-1 and abs(sum(x[2] for x in streams)-cfg['proxy_total_weight'])<1e-9
        assert ('C3' in cfg['additions'])==(v=='V38')
        hrecs=spec['heads'] if method=='TransferExpanded' else sorted(
            [r for r in adapt['oof_models'] if r.get('context')==ctx],key=lambda r:r['held_fold'])
        assert len(hrecs)==5
        heads=[joblib.load(Ev.checked(root,r)) for r in hrecs]
        STATE.clear(); STATE.update(streams=streams,candidates=cand,best_weight=cfg['best_weight'],method=method,
            heads=heads,fold=fold,r6=[x[0] for x in streams].index('R6'),r7=[x[0] for x in streams].index('R7'),
            c4={s:nms(native['C4'][s],.9) for s in stems},best={s:nms(native['Best'][s],.7) for s in stems})
        with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('fork')) as pool:
            for job in [j for j in jobs if j['version']==v]:
                d=out/job['id']; rp=d/'result.json'
                if rp.exists():
                    r=P.read(rp); assert r['manifest_sha256']==mh and r['prediction_sha256']==sha(d/'predictions.json.gz')
                    assert P.read(d/'exit_code.json')['result_sha256']==sha(rp)
                    results[job['id']]=r; continue
                t=time.monotonic(); d.mkdir(parents=True,exist_ok=True)
                old_dir=reuse/job['id'] if reuse else None
                reused_score=None
                if old_dir and (old_dir/'predictions.json.gz').is_file():
                    import shutil
                    if (old_dir/'result.json').is_file():
                        previous=P.read(old_dir/'result.json')
                        assert previous['job']==job and previous['prediction_sha256']==sha(old_dir/'predictions.json.gz')
                        assert P.read(old_dir/'exit_code.json')['exit_code']==0
                        reused_score=previous['metrics']
                    shutil.copyfile(old_dir/'predictions.json.gz',d/'predictions.json.gz')
                    loaded=E.unpack(P.read(d/'predictions.json.gz')); pred={s:loaded[s] for s in stems}
                else:
                    pred=dict(pool.map(predict,((s,job) for s in stems),chunksize=10)); pred={s:pred[s] for s in stems}
                assert all(len(rows)<=100 and all(valid_box(b) for b in rows) for rows in pred.values())
                E.save_bank(d/'predictions.json.gz',pred); met=reused_score or E.metrics(truth,pred)
                replay=None
                if job['kind']=='frozen-control':
                    arm=job['id'].split('-')[1]
                    hist=(root/f'runs/ops/r45-strong-pool-20261207/attempt-01/results/{v}'/
                          {'none':'baseline','Final4':'R45Final','Best4':'R45Best'}.get(arm,'_')) if arm in ('none','Final4','Best4') else jr/f'results/{v}'/('Tau005R45' if arm=='tau05' else arm)
                    hr=P.read(hist/'result.json'); hp=hist/'predictions.json.gz'
                    assert sha(hp)==hr['prediction_sha256']
                    old=E.unpack(P.read(hp)); mismatched=[s for s in stems if old[s]!=pred[s]]
                    diffs={k:met[k]-hr['metrics'][k] for k in ('mAP50-95','AP50','AP75','AP90','AP95')}
                    # Production venv was already accepted. Historical research
                    # used numpy2/ensemble-boxes1.0.9. Near a frozen head split,
                    # float32 WBF ULPs can perturb utility and tied rankings.
                    # Record geometry changes rather than re-running production
                    # numerical admission. Use current matched controls throughout.
                    assert max(map(abs,diffs.values()))<1e-4,(job['id'],diffs)
                    from scipy.optimize import linear_sum_assignment
                    max_geometry=0.; max_confidence=0.; shape_changes=[]
                    for s in stems:
                        aa=np.array([[b.category,*b.xywh,b.confidence] for b in pred[s]])
                        bb=np.array([[b.category,*b.xywh,b.confidence] for b in old[s]])
                        if aa.shape!=bb.shape:
                            shape_changes.append(s); continue
                        if not len(aa): continue
                        costs=np.abs(aa[:,None,1:5]-bb[None,:,1:5]).max(2)+(aa[:,None,0]!=bb[None,:,0])*100
                        ii,jj=linear_sum_assignment(costs)
                        max_geometry=max(max_geometry,float(costs[ii,jj].max()))
                        max_confidence=max(max_confidence,float(np.abs(aa[ii,5]-bb[jj,5]).max()))
                    replay={'historical_result':str(hist/'result.json'),'historical_prediction_sha256':sha(hp),
                            'different_image_rows':len(mismatched),'metric_difference':diffs,
                            'matched_max_coordinate_difference':max_geometry,'matched_max_confidence_difference':max_confidence,
                            'row_count_changed_stems':shape_changes,
                            'tolerance':'each historical AP drift <0.01pp; geometry comparison descriptive, production environment already admitted'}
                    del old
                control=results.get(job.get('control',''))
                delta=None if control is None else {k:100*(met[k]-control['metrics'][k]) for k in ('mAP50-95','AP50','AP75','AP90','AP95')}
                total=sum(x[2] for x in streams)+sum(w for _,w in job['r45'])+sum(w for _,w in job['family'])-(4 if job['replace_c3'] else 0)
                r={'job':job,'manifest_sha256':mh,'metrics':met,'delta_pp':delta,'historical_replay':replay,
                   'prediction_sha256':sha(d/'predictions.json.gz'),'head_sha256':[r['sha256'] for r in hrecs],
                   'wbf_total_weight':total,'seconds':time.monotonic()-t,'exit_code':0,
                   'reused_prediction_from':str(old_dir) if old_dir and (old_dir/'predictions.json.gz').is_file() else None}
                write(rp,r); write(d/'exit_code.json',{'exit_code':0,'result_sha256':sha(rp)})
                results[job['id']]=r; write(out/'progress.json',{'completed':len(results),'total':len(jobs),'last':job['id']})
                print(job['id'],round(100*met['mAP50-95'],5),delta,round(r['seconds'],1),flush=True)
                del pred; gc.collect()
    write(out/'complete.json',{'exit_code':0,'manifest_sha256':mh,'groups':len(results),'expected':len(jobs)})
    write(out/'summary.json',results)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--workers',type=int,default=2)
    p.add_argument('--reuse-results',type=Path)
    main(p.parse_args())
