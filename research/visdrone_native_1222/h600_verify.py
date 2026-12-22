"""Separate reader: recompute all held-out aggregate AP and intersection counters from saved *.npz, not runner summaries."""
from h600_native import D,OUT,sha,read
from pathlib import Path
import numpy as np, json
S=D/'score';r=read(S/'result.json');seal=read(S/'before-labels.json');native=read(OUT/'h600-complete.json')
assert r['blind_seal']==sha(S/'before-labels.json') and native['native_sha256']==seal['banks'] and all(sha(S/k)==h for k,h in seal['files'].items())
P1=Path.home()/'projects/mmd/runs/research/dot62-h2x-depth-ordinal-p1-20261221a/score'
base=read(P1/'complete.json');assert sha(P1/'complete.json')=='57c5ef13772c3e115b3068a7ee2d846e0d726420ac3189644997cf42f0180f02'
null={'P2E2':'b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5','P13E2':'9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23'}
def arr(p,s):
 assert sha(p)==s
 with np.load(p,allow_pickle=False) as g:
  assert g['winners'].shape==(4028,10) and g['per_class'].shape==(12,10) and len(set(g['stems'].tolist()))==600 and np.abs(g['per_class'].mean()-g['ap'][0,0])<1e-6
  return [g[x] for x in ('ap','winners','per_class')]
gains={};npairs=0
for p,q in r['results'].items():
 v={k:arr(S/(p+'-'+k+'.npz'),r['assets'][p+'-'+k+'.npz']) for k in ('V','C','VR')}
 if p!='single':
  nm=p+'-E10.npz';v['A']=arr(P1/nm,base['pinned_asset_arrays'][nm]);v['null']=arr(D.parent/'dot-null-slot-20261222/private'/(p+'-null-scores.npz'),null[p])
 gains[p]={}
 for k,y in q.items():
  if k=='mAP_pct':
   assert all(abs(z-v[t][0][0,0])<1e-9 for t,z in y.items());continue
  f,t=k.split('-');a,b=v[f],v[t];g=(a[1]>=0)&(b[1]<0);l=(a[1]<0)&(b[1]>=0);d=a[0]-b[0];npairs+=1
  assert np.isclose(d[0,0],y['delta_pp']) and np.isclose(d[606,0],y['delta_novel_pp']) and np.allclose((a[2]-b[2]).mean(1),y['class_delta']) and np.array_equal(g.sum(0),[q['gt'] for q in y['tp_gain']]) and np.array_equal(l.sum(0),[q['gt'] for q in y['tp_loss']]);gains[p][k]=g
for t,z in r['same_gt_new_both_pools'].items():assert [c['gt'] for c in z]==(gains['P2E2'][t]&gains['P13E2'][t]).sum(0).tolist()
print(json.dumps({'verified':'CPU-only native receipts; exact A/null and 9 official arm arrays; mAP,12 class AP, 145-novel group, 10-IoU winner identities, cross-pool gain intersections','independent_process':True,'comparisons':npairs,'result_sha256':sha(S/'result.json'),'native_receipt_sha256':sha(OUT/'h600-complete.json')},indent=2))
