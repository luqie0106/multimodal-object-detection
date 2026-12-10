"""Replace the frozen RGB2 slot only. No search, fitting, GPU or Test1000."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,copy,json,sys,time,hashlib
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

POOL_NAMES=('V36-dual22-addRGB2','V36-dual22-addRGB2-ECDet2')

def complete_receipt(*,candidate_sha,source_sha,pool_runner_sha,old_manifest_sha,heads,results,scope):
    """Persist the named recipe results consumed by the KD continuation gate."""
    passed=(all(name in results and results[name].get('status')=='complete'
                and results[name].get('exit_code')==0
                and results[name].get('full_pool_evaluation') is True for name in POOL_NAMES))
    checked=(all(name in results and results[name].get('status')=='checked'
                 and results[name].get('exit_code')==0
                 and results[name].get('full_pool_evaluation') is False for name in POOL_NAMES))
    return {'schema':'mmd-heterogeneous-kd-fixed-pool-v1','status':'passed' if passed else ('checked' if checked else 'failed'),
       'exit_code':0 if passed or checked else 1,'candidate_sha256':candidate_sha,
       'source_sha256':source_sha,'pool_runner_sha256':pool_runner_sha,
       'old_manifest_sha256':old_manifest_sha,'heads':heads,'results':results,'scope':scope}

def main(a):
    root=a.root.resolve();sys.path.insert(0,str(Path(__file__).resolve().parents[2]));sys.path.append(str(root));os.chdir(root)
    import joblib
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from research import rpsb_final60_pool as C
    from r9_cpu.d2_rt_duplicates_lib import nms
    from importlib.metadata import version
    if a.out.exists():raise FileExistsError('unique output required')
    old=root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results';oldm=P.read(old/'manifest.json');oldresults=P.read(old/'summary.json')
    for p,h in oldm['source_sha256'].items():
        if sha(root/p)!=h:raise ValueError('frozen runtime changed '+p)
    if {k:version(k) for k in oldm['environment']}!=oldm['environment']:raise ValueError('frozen fusion environment changed')
    recipe,_=Ev.frozen_assets(root);spec=P.read(root/'mmd_r38_r39_v16.json')
    stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
    truth,_=E.truth_inputs(root,spec,stems)
    if len(stems)!=600 or sum(map(len,truth.values()))!=4028:raise ValueError('H600 identity')
    if sha(a.candidate)!=a.candidate_sha:raise ValueError('new candidate SHA')
    # Use raw Top300 parent-NMS70, exactly as the existing RGB parent slot.
    payload=P.read(a.candidate)
    if 'rows' in payload:payload=payload['rows']
    adapted=a.out/'adapted.json.gz';a.out.mkdir(parents=True);E.save_bank(adapted,E.unpack(payload))
    cb=P.read_candidate_rows(adapted,stems)
    cb={s:nms([b for b in cb[s] if b.confidence>=.001],.7) for s in stems}
    records,_=Ev.source_records(root,spec);streams=[(r['name'],Ev.load_bank(root,r,stems),float(r['weight'])) for r in records]
    native={n:Ev.load_bank(root,oldm['inputs'][n],stems) for n in ('C3','C4','Best','Final')}
    candidates={'Replacement':cb}
    # RGB mother remains available for exact replay checks against stored control.
    bank=P.read_candidate_rows(Ev.checked(root,oldm['inputs']['RGB']),stems)
    candidates['RGB']={s:nms([b for b in bank[s] if b.confidence>=.001],.7) for s in stems}
    for n in ('R45Final','R45Best'):
        p=root/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'/f'{n}-nms70.json.gz'
        if sha(p)!=oldm['inputs'][n]['cache_sha256']:raise ValueError('R45 identity')
        candidates[n]=E.unpack(P.read(p))
    ep=root/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
    if sha(ep)!='ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0':raise ValueError('ECDet identity')
    eb=E.unpack(P.read(ep)['rows']);candidates['ECDet']={s:nms([b for b in eb[s] if b.confidence>=.001],.7) for s in stems}
    cfg=recipe['contexts']['V32']
    for n,w in cfg['additions'].items():streams.append((n,{s:nms(native[n][s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
    folds=P.read(Ev.checked(root,spec['folds']))['folds'];fold={r['stem']:i for i,rows in enumerate(folds) for r in rows}
    heads=[joblib.load(Ev.checked(root,r)) for r in spec['heads']]
    C.STATE.clear();C.STATE.update(streams=streams,candidates=candidates,best_weight=cfg['best_weight'],method='TransferExpanded',heads=heads,fold=fold,
       r6=[x[0] for x in streams].index('R6'),r7=[x[0] for x in streams].index('R7'),c4={s:nms(native['C4'][s],.9) for s in stems},best={s:nms(native['Best'][s],.7) for s in stems})
    names=list(POOL_NAMES);ecroot=root/'runs/ops/ecdet-closeout-fusion-20261210/results';ecsum=P.read(ecroot/'summary.json');result={}
    for name in names:
        rec=(oldresults if name==names[0] else ecsum)[name];job=copy.deepcopy(rec['job'])
        # Both exact frozen jobs must contain a unique same-weight RGB2 slot.
        if sum(n=='RGB' and w==2.0 for n,w in job['family'])!=1 or job['replace_c3']:raise ValueError('RGB2 slot contract')
        baseline_path=(old if name==names[0] else ecroot)/name/'predictions.json.gz'
        if sha(baseline_path)!=rec['prediction_sha256']:raise ValueError('baseline SHA')
        baseline=E.unpack(P.read(baseline_path))
        for s in stems[:8]:
            if C.predict((s,job))[1]!=baseline[s]:raise ValueError('frozen mother replay differs')
        job['family']=[['Replacement' if n=='RGB' else n,w] for n,w in job['family']]
        t=time.monotonic()
        if a.check_only:
            replay=dict(C.predict((s,job)) for s in stems[:8])
            if any(replay[s]!=baseline[s] for s in replay):raise ValueError('mother candidate replacement differs')
            result[name]={'status':'checked','eight_image_replay_exact':True,'full_pool_evaluation':False,'exit_code':0};continue
        pred=dict(C.predict((s,job)) for s in stems);metrics=E.metrics(truth,pred)
        E.save_bank(a.out/f'{name}.json.gz',pred)
        result[name]={'status':'complete','job':job,'metrics':metrics,'mother_metrics':rec['metrics'],'delta_mother_map_pp':100*(metrics['mAP50-95']-rec['metrics']['mAP50-95']),
             'prediction_sha256':sha(a.out/f'{name}.json.gz'),'baseline_sha256':rec['prediction_sha256'],'seconds':time.monotonic()-t,
             'full_pool_evaluation':True,'exit_code':0}
    receipt=complete_receipt(candidate_sha=a.candidate_sha,source_sha=sha(__file__),pool_runner_sha=sha(C.__file__),
       old_manifest_sha=sha(old/'manifest.json'),heads=[r['sha256'] for r in spec['heads']],results=result,
       scope='H600 noFull OOF frozen RGB2 replacement only; compare control versus KD receipts; online scores unused')
    C.write(a.out/'complete.json',receipt)
    print(json.dumps({'exit_code':receipt['exit_code'],'status':receipt['status'],'out':str(a.out)}))
    if receipt['exit_code']!=0:raise SystemExit(receipt['exit_code'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true',help='CPU mother input: exact 8-image baseline and replacement replay only');p.add_argument('--root',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--candidate-sha',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
