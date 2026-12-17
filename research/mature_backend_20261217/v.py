import os,sys,time,hashlib,json
from pathlib import Path
from importlib.metadata import version
from collections import Counter
from dataclasses import replace
import numpy as np
import joblib
ROOT=Path.cwd(); OUT=Path(__file__).parent
R=ROOT/'runs/research'; src=R/'irx-real-k-pair-20261217a/source'
sys.path[:0]=[str(ROOT),str(src)]
from contract import DATA,F as IRX,REF_P,REF_SHA,PROTECTED
from research.r45 import evaluate as Ev
from research import rpsb_final60_pool as C
import r38_r39_evaluate as E
import r15_score as P
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import Box
from postproc_eval import fuse,submit,CUTOFF
from research.r44_production.fusion import make_pool,pool_features
import ensemble_boxes.ensemble_boxes_wbf as W
assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.sched_getaffinity(0)=={7}
oldm=P.read(ROOT/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json')
assert {k:version(k) for k in oldm['environment']}==oldm['environment']
for k,v in oldm['source_sha256'].items():assert C.sha(ROOT/k)==v,k
recipe,_=Ev.frozen_assets(ROOT);spec=P.read(ROOT/'mmd_r38_r39_v16.json')
allstem=[p.stem for p in Ev.validation_images(Ev.checked(ROOT,spec['manifest']),ROOT)]
assert len(allstem)==len(set(allstem))==600
chosen=set(allstem)
stems=[s for s in allstem if s in chosen]
fold={r['stem']:i for i,x in enumerate(P.read(Ev.checked(ROOT,spec['folds']))['folds']) for r in x}
heads=[joblib.load(Ev.checked(ROOT,r)) for r in spec['heads']];assert all(m.n_features_in_==32 for m in heads)
def take(doc,selector='',thr=None,minp=.001):
    for k in selector.replace('\\','.').split('.'):
        if k:doc=doc[k]
    assert set(doc)==set(allstem)
    rows=E.unpack({s:doc[s] for s in stems})
    if thr is not None:return {s:nms([b for b in rows[s] if b.confidence>=minp],thr) for s in stems}
    return rows
def bank(r):return take(P.read(Ev.checked(ROOT,r)),r.get('selector',''),r.get('nms'),0.)
records,_=Ev.source_records(ROOT,spec)
streams=[(r['name'],bank(r),float(r['weight'])) for r in records]
native={n:bank(oldm['inputs'][n]) for n in ('C3','C4','Best')}
cfg=recipe['contexts'][C.CTX['V38'][0]]
for n,w in cfg['additions'].items():
    streams.append((n,{s:nms(native[n][s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
jr=ROOT/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'
job=P.read(DATA/'fixed_pool/summary.json')['P13E2']['recipe']
assert job==P.read(ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/summary.json')['V38-dual44-control-ECDet2']['job']
assert job['family']==[['ECDet',2.]] and job['version']=='V38' and job['tau']==.001 and not job['replace_c3']
for n,w in job['r45']:
    q=jr/f'{n}-nms70.json.gz';assert C.sha(q)==oldm['inputs'][n]['cache_sha256']
    streams.append((n,take(P.read(q)),float(w)))
assert C.sha(IRX)==PROTECTED[IRX] and C.sha(REF_P)==REF_SHA
streams.append(('ECDet',take(P.read(IRX),'rows',.7),2.))
labels=[n for n,_,_ in streams];ww=np.array([w for _,_,w in streams]);print('SLOTS',labels,ww,sum(ww),flush=True)
ix={n:labels.index(n) for n in ('XFinal','ECDet','R6','R7')}
assert len(labels)==len(set(labels))==25 and abs(sum(ww)-42.5)<1e-12 and ww[ix['ECDet']]==2 and ww[ix['XFinal']]==4
c4={s:nms(native['C4'][s],.9) for s in stems};best={s:nms(native['Best'][s],.7) for s in stems}
import pickle,warnings
from research.r44_production.fusion import rerank_pool
warnings.filterwarnings('ignore',message='Zero area box skipped:.*')
anchor=P.read(DATA/'fixed_pool/summary.json')
assert not os.environ['CUDA_VISIBLE_DEVICES']
def write(k,z):
 (OUT/k).write_text(json.dumps(z,indent=2,default=lambda v:v.tolist(),allow_nan=False))
def note(*args):
 print(*args,'cpu',round(time.process_time(),3),flush=True)
def seal(p):
 t=time.process_time()
 pref=DATA/'fixed_pool'/p/'predictions.json.gz'
 assert C.sha(pref)==anchor[p]['sha256']
 exact=take(P.read(pref))
 jobp=anchor[p]['recipe']
 assert jobp==P.read(ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/summary.json')[jobp['id']]['job']
 w=list(map(float,ww))
 for n,x in jobp['r45']:w[labels.index(n)]=x
 assert sum(w)=={'P2E2':38.5,'P13E2':42.5}[p]
 raws=[]
 for i,s in enumerate(stems,1):
  seq=[v[s] for _,v,_ in streams]
  fused=fuse(seq,.75,w)
  pool,kind=make_pool(fused,c4[s],best[s],sum(w),cfg['best_weight'])
  ranked=rerank_pool(pool,seq[ix['R6']],seq[ix['R7']],kind,heads[fold[s]],'TransferExpanded')
  assert ranked==exact[s]
  by={(b.category,b.xywh):b.confidence for b in pool}
  assert len(by)==len(pool)
  raws.extend(by[b.category,b.xywh] for b in ranked)
  if i%200==0:note(p,i)
 row=np.asarray(raws,float)
 np.savez(OUT/(p+'-staging.npz'),stems=stems,raw=row,offsets=np.r_[0,np.cumsum([len(exact[s]) for s in stems])],old=np.array([b.confidence for s in stems for b in exact[s]]));(OUT/(p+'-staging.npz')).rename(OUT/(p+'-RAW.npz'))
 return exact,row
refs={p:seal(p) for p in anchor}
del streams,native,c4,best
import gc;gc.collect()
sys.path.insert(0,str(R/'r25-a-b1t-20261215'))
import b1_transfer as T
vheads,lock=T.locked_heads()
RA=T.shared()
from rank import support
assert vheads['V-only'].n_features_in_==24
tables={p:[] for p in refs}
for path,h in T.H_PATHS:
 assert C.sha(path)==h
 raw=RA.C.candidates(path,stems)
 for p,(exact,sr) in refs.items():
  tables[p].append(np.vstack([support(exact[s],raw[s]) for s in stems]))
 del raw
 note('support',path.name)
for p,(exact,sr) in refs.items():
 rows=[x for s in stems for x in exact[s]]
 off=np.r_[0,np.cumsum([len(exact[s]) for s in stems])]
 old=np.array([x.confidence for x in rows],float)
 assert len(sr)==len(rows) and np.all((sr>0)&(sr<=1))
 c=old**2/sr
 assert np.all((c>=.001-1e-10)&(c<=1.+1e-10))
 v=np.column_stack(tables[p]).astype(np.float32)
 assert v.shape==(len(rows),24) and np.isfinite(v).all()
 z=vheads['V-only'].predict(v)
 score=np.sqrt(sr*(c+np.clip(z,.001,1))/2)
 assert np.isfinite(score).all() and np.all((score>=0)&(score<=1))
 new={s:sorted([replace(b,confidence=float(score[off[i]+j])) for j,b in enumerate(exact[s])],key=lambda b:-b.confidence) for i,s in enumerate(stems)}
 assert all(sorted((b.category,b.xywh) for b in new[s])==sorted((b.category,b.xywh) for b in exact[s]) for s in stems)
 np.savez_compressed(OUT/(p+'-support.npz'),stems=stems,offsets=off,raw=sr,credit=c,V=v,score=score,z=z,orig=old)
 out=OUT/(p+'-v.pkl')
 with out.open('xb') as f:pickle.dump({'REF':exact,'V-only':new},f,5)
 write(p+'-v-manifest.json',dict(head_sha=lock['model_sha'],source={str(a):b for a,b in T.H_PATHS},raw_support_sha=C.sha(OUT/(p+'-support.npz')),anchor_sha=anchor[p]['sha256'],seal=C.sha(out),changed=int((score!=old).sum()),rows=len(score),support=(v[:,::8]>0).sum(0)))
 note(p,'support locked',len(rows))
sys.path.insert(0,str(R/'ap-preservation-a-20261216a'))
import assess as S
S.ledger.Counter=Counter
gt,_=E.truth_inputs(ROOT,spec,stems)
assert list(gt)==stems and sum(map(len,gt.values()))==4028
fdoc=P.read(Ev.checked(ROOT,spec['folds']))['folds']
group={r['stem']:str(r['scene']) for fold in fdoc for r in fold}
gs=sorted(set(group.values()))
assert len(gs)==364
gm={g:i for i,g in enumerate(gs)}
gids=np.array([gm[group[x]] for x in stems])
draw=np.random.default_rng(20261207).multinomial(len(gs),np.full(len(gs),1/len(gs)),size=600)[:,gids]
ws=np.vstack([np.ones(600,dtype=int),draw,*[np.array([int(fold[s]==k) for s in stems]) for k in range(5)]])
cnt=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
keys={(s,j):i for i,(s,j) in enumerate((s,j) for s in stems for j in range(len(gt[s])))}
for p in anchor:
 t=time.process_time()
 with (OUT/(p+'-v.pkl')).open('rb') as f:pred=pickle.load(f)
 results={'classes':S.CLASSES,'metrics':S.META,'arms':{}}; ledger={'stems':stems}
 for k,bank in pred.items():
  a=S.assess_arm(bank,gt,stems,ws,cnt,keys,None,p+'-'+k)
  if k=='REF':
   assert abs(a['ap'][0,0]-anchor[p]['irx_pct']['mAP50-95'])<1e-8
   r=a
  u,v=a['winners']>=0,r['winners']>=0
  delta=a['ap']-r['ap']
  rec=dict(ap=a['ap'][0],delta=delta[0],ci95=np.quantile(delta[1:601],(.025,.975),axis=0),fold=delta[601:,0],class_ap=a['per_class'],gained=(u&~v).sum(0),lost=(v&~u).sum(0),old=v.sum(0))
  ledger[k+'_winners']=a['winners'];ledger[k+'_ap']=a['ap']
  results['arms'][k]=rec
  note(p,k,a['ap'][0,0],delta[0,0],rec['ci95'][:,0])
 results['score_cpu']=time.process_time()-t
 write(p+'-v-ap.json',results)
 np.savez_compressed(OUT/(p+'-v-ledger.npz'),**ledger)
