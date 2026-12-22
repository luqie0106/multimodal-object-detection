"""After all blind exports and fixed scores: native capacity vs actual matched-TP changes (including same-GT intersection)."""
import os,sys,gzip,json,hashlib
from pathlib import Path
import numpy as np
from collections import defaultdict,Counter
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor'
sys.path.insert(0,str(R));import e05_competition_eval as E
P2='P2E2';P13='P13E2';arms=['F12','O','S','T'];th=np.array(E.IOU_THRESHOLDS)[None,:]
lp=R/'runs/research/dot62-blank-search-20261221/mature-ledger.json';assert hashlib.sha256(lp.read_bytes()).hexdigest()=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
ledger=json.loads(lp.read_bytes());idx=defaultdict(list)
for i,a in enumerate(ledger):idx[a['s']].append(i)
n=len(ledger);nc={key:np.zeros(n) for key in arms};na={key:np.zeros(n) for key in arms};classes=np.array([a['c'] for a in ledger]);sc=np.array([a['sc'] for a in ledger])
for stem,items in idx.items():
 z=json.loads(gzip.decompress((D/'formal-e3/out'/(stem+'.json.gz')).read_bytes()));ww,hh=z['size']
 for arm,rows in z['arms'].items():
  pred=[E.Box(int(c),((x+xx)/(2*ww),(y+yy)/(2*hh),(xx-x)/ww,(yy-y)/hh),float(v)) for c,v,x,y,xx,yy in rows]
  for i in items:
   l=ledger[i];gt=E.Box(E.CLASSES.index(l['c']),tuple(l['bbox']));io=np.array([E.iou(gt.xyxy,p.xyxy) for p in pred]);cat=np.array([p.category==gt.category for p in pred],dtype=bool);na[arm][i]=io.max(initial=0);nc[arm][i]=io[cat].max(initial=0)
rs={}
def count(x):
 return dict(targets=x.sum(0).tolist(),scenes=[int(len(set(sc[x[:,j]]))) for j in range(10)])
for arm in arms:
 per={};gs={};ls={};gs_null={}
 for pool,ns in ((P2,'b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5'),(P13,'9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23')):
  old_any=np.array([a[pool]['any'] for a in ledger])[:,None];old_cls=np.array([a[pool]['same'] for a in ledger])[:,None];native=nc[arm][:,None]>=th
  p=D/('mature-'+arm)/(pool+'-scores.npz');q=D.parent.parent/'dot-null-slot-20261222/private'/(pool+'-null-scores.npz');assert hashlib.sha256(q.read_bytes()).hexdigest()==ns
  with np.load(p) as f: wins=f['winners']>=0; assert f['stems'].tolist()==list(idx)
  with np.load(q) as f: null=f['winners']>=0; assert f['stems'].tolist()==list(idx)
  old=np.array([a[pool]['wins'] for a in ledger],dtype=bool);g=wins&~old;l=old&~wins;gs[pool]=g;ls[pool]=l;gs_null[pool]=wins&~null
  groups={'old_no_geometry':old_any<th,'old_has_geometry_no_label':(old_any>=th)&(old_cls<th),'old_already_has_correct_geometry':old_cls>=th}
  per[pool]={k:dict(native=count(m&native),native_final_gained_over_A=count(m&native&g),native_final_gained_over_null=count(m&native&gs_null[pool]),all_final_lost_over_A=count(m&l)) for k,m in groups.items()}
 per['both_same_target_new_vs_A']=count(gs[P2]&gs[P13]);per['both_same_target_lost_vs_A']=count(ls[P2]&ls[P13]);per['both_same_target_new_vs_null']=count(gs_null[P2]&gs_null[P13])
 rs[arm]=per
for a,b in [('T','S'),('T','O'),('O','F12')]:
 x=(nc[a][:,None]>=th)&(nc[b][:,None]<th);gains=[];loss=[]
 for pool in (P2,P13):
  with np.load(D/('mature-'+a)/(pool+'-scores.npz')) as f: va=f['winners']>=0
  with np.load(D/('mature-'+b)/(pool+'-scores.npz')) as f: vb=f['winners']>=0
  gains.append(va&~vb);loss.append(vb&~va)
 y=x&gains[0]&gains[1]
 rs[a+'-'+b]=dict(unique_same_class_native=count(x),native_and_both_final_gain=count(y),all_both_gain=count(gains[0]&gains[1]),all_both_loss=count(loss[0]&loss[1]),classes_native_both_gain=[dict(Counter(classes[y[:,i]])) for i in range(10)])
with (D/'matched-target-attribution.json').open('x') as f:json.dump(rs,f)
