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
stems=allstem
fold={r['stem']:i for i,x in enumerate(P.read(Ev.checked(ROOT,spec['folds']))['folds']) for r in x}
heads=[joblib.load(Ev.checked(ROOT,r)) for r in spec['heads']];assert all(m.n_features_in_==32 for m in heads)
import pickle,warnings
anchor=P.read(DATA/'fixed_pool/summary.json')
assert not os.environ['CUDA_VISIBLE_DEVICES']
def write(k,z):
 (OUT/k).write_text(json.dumps(z,indent=2,default=lambda v:v.tolist(),allow_nan=False))
def note(*args):
 print(*args,'cpu',round(time.process_time(),3),flush=True)
sys.path.insert(0,str(R/'r25-a-b1t-20261215'))
import b1_transfer as T
RA=T.shared()
ec=R/'ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
espec=P.read(ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/plan.json')
sources={'A_original':T.H_PATHS[0],'E_RGB1400':(ec,espec['ecdet_raw_sha256']),'I_IRX1400':(IRX,PROTECTED[IRX])}
assert C.sha(IRX)==PROTECTED[IRX]
allpred={}; counts={}
for p in anchor:
 fp=DATA/'fixed_pool'/p/'predictions.json.gz'
 assert C.sha(fp)==anchor[p]['sha256']
 allpred[p]={'REF':E.unpack(P.read(fp))}
 counts[p]={}
for role,(path,h) in sources.items():
 assert C.sha(path)==h
 F=RA.C.candidates(path,stems)
 for p,dct in allpred.items():
  t0=time.process_time(); changed=0; eligible=0; selfmatch=0
  preds={}
  for s in stems:
   same={}
   for b in F[s]: same.setdefault(b.category,[]).append((b.xyxy,b.confidence))
   preds[s]=out=[]
   for a in dct['REF'][s]:
    b=a.xyxy
    matches=[(RA.A.iou(b,q),conf,q) for q,conf in same.get(a.category,())]
    z=max(matches,key=lambda x:x[:2],default=None)
    if z is None or z[0]<.50:out.append(a);continue
    eligible+=1
    v=np.asarray(z[2])
    if RA.C.box_at(a,np.clip(v,0,1)).xywh==a.xywh:selfmatch+=1;out.append(a);continue
    bb=np.asarray(b)
    alt=RA.C.box_at(a,bb+(v-bb)/4)
    out.append(alt);changed+=int(alt.xywh!=a.xywh)
   assert [(x.category,x.confidence) for x in out]==[(x.category,x.confidence) for x in dct['REF'][s]]
  dct[role]=preds
  counts[p][role]=dict(eligible=eligible,self_match=selfmatch,changed=changed,geometry_cpu=time.process_time()-t0)
  note(p,role,counts[p][role])
 del F
for p,dct in allpred.items():
 out=OUT/(p+'-fnative.pkl')
 with out.open('xb') as f:pickle.dump(dct,f,5)
 write(p+'-fnative-manifest.json',dict(source={str(a):b for a,b in sources.values()},anchor_sha=anchor[p]['sha256'],seal=C.sha(out),counts=counts[p]))
del allpred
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
 with (OUT/(p+'-fnative.pkl')).open('rb') as f:pred=pickle.load(f)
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
 write(p+'-fnative-ap.json',results)
 np.savez_compressed(OUT/(p+'-fnative-ledger.npz'),**ledger)
