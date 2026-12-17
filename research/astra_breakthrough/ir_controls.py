"""H600 S0-only causal input ablation. Same trained weights, same slots and credit heads."""
import os,sys,time,resource,json,gc
from pathlib import Path
from importlib.metadata import version
import joblib
assert os.environ['CUDA_VISIBLE_DEVICES']==''
root=Path.cwd()
sys.path.insert(0,str(root))
import r15_score as P
import r38_r39_evaluate as E
from research.r45 import evaluate as Ev
from research import rpsb_final60_pool as C
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import score_competition
t0=time.time()
data=root/'runs/research/irx-r12-20261213a/train'
refs=P.read(data/'fixed_pool/summary.json')
old=P.read(root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json')
assert {k:version(k) for k in old['environment']}==old['environment']
for k,v in old['source_sha256'].items(): assert C.sha(root/k)==v
recipe,_=Ev.frozen_assets(root)
spec=P.read(root/'mmd_r38_r39_v16.json')
names=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
fold={r['stem']:i for i,rr in enumerate(P.read(Ev.checked(root,spec['folds']))['folds']) for r in rr}
records,_=Ev.source_records(root,spec)
streams=[(r['name'],Ev.load_bank(root,r,names),float(r['weight'])) for r in records]
native={n:Ev.load_bank(root,old['inputs'][n],names) for n in ('C3','C4','Best')}
ctx,method=C.CTX['V38']
cfg=recipe['contexts'][ctx]
for k,w in cfg['additions'].items():
    streams.append((k,{s:nms(native[k][s],cfg['c4_nms'] if k=='C4' else .7) for s in names},float(w)))
cand={}
for n in ('R45Final','R45Best'):
    p=root/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'/f'{n}-nms70.json.gz'
    assert C.sha(p)==old['inputs'][n]['cache_sha256']
    cand[n]=E.unpack(P.read(p))
C.STATE.update(streams=streams,candidates=cand,best_weight=cfg['best_weight'],method=method,
               heads=[joblib.load(Ev.checked(root,r)) for r in spec['heads']],fold=fold,
               r6=[x[0] for x in streams].index('R6'),r7=[x[0] for x in streams].index('R7'),
               c4={s:nms(native['C4'][s],.9) for s in names},best={s:nms(native['Best'][s],.7) for s in names})
del native
def set_slot(mode):
    d=data/(mode+'_export')
    score=P.read(d/'final_ema_h600_score.json')
    p=d/'final_ema_h600_raw_top300.json'
    assert score['full_h600'] and score['images']==600 and score['raw_sha256']==C.sha(p)
    raw=E.unpack(P.read(p)['rows'])
    assert set(raw)==set(names)
    cand['ECDet']={s:nms([b for b in raw[s] if b.confidence>=.001],.70) for s in names}
    print(mode,score.get('ir_mode'),score['raw_sha256'],flush=True)
set_slot('final')
for k,v in refs.items():
    ref=E.unpack(P.read(data/'fixed_pool'/k/'predictions.json.gz'))
    assert all(list(C.predict((s,v['recipe']))[1])==ref[s] for s in names[::50])
    del ref
gt,_=E.truth_inputs(root,spec,names)
assert len(names)==600 and sum(map(len,gt.values()))==4028
for mode in ['zero','shuffle']:
    del cand['ECDet']
    gc.collect()
    set_slot(mode)
    for k,v in refs.items():
        pred=dict(C.predict((s,v['recipe'])) for s in names)
        met=score_competition(gt,pred)
        base=P.read(data/'fixed_pool'/k/'result.json')['metrics']
        print('SCORE',json.dumps(dict(pool=k,mode=mode,overall=100*met['mAP50-95'],
              real=100*base['mAP50-95'],real_minus_control=100*(base['mAP50-95']-met['mAP50-95']),
              real_minus_control_by_class={c:100*(base['per_class'][c]['AP50-95']-m['AP50-95']) for c,m in met['per_class'].items()},
              seconds=time.time()-t0,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
        del pred
