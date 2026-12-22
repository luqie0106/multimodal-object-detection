"""Intersect both pools' actual winner keys with native V, C and old any-geometry before claiming replication."""
from h600_native import *
import numpy as np
from collections import Counter
S=D/'score';r=read(S/'result.json');assert read(OUT/'scores-readback.json')['result_sha256']==sha(S/'result.json')
P=ROOT/'runs/research/dot62-h2x-depth-ordinal-p1-20261221a/score';A=read(P/'complete.json');assert sha(P/'complete.json')=='57c5ef13772c3e115b3068a7ee2d846e0d726420ac3189644997cf42f0180f02'
oldf=ROOT/'runs/research/dot62-blank-search-20261221/mature-ledger.json';assert sha(oldf)=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6';old=read(oldf);assert len(old)==4028
labels=r['classes'];cls=np.array([labels.index(v['c']) for v in old]);t=np.array(r['iou'])
def xy(x):
 x=np.array(x);return np.r_[x[:2]-x[2:]/2,x[:2]+x[2:]/2]
def native(k):
 p=OUT/(k+'.json.gz');assert sha(p)==read(OUT/'independent-native.json')['native_sha256'][k];z=read(p);o=[]
 for c,i in zip(cls,old):
  g=xy(i['bbox']);bb=np.array([x[1:5] for x in z[i['s']] if x[0]==c]).reshape(-1,4);bx=np.c_[bb[:,:2]-bb[:,2:]/2,bb[:,:2]+bb[:,2:]/2];intx=np.maximum(0,np.minimum(g[2:],bx[:,2:])-np.maximum(g[:2],bx[:,:2])).prod(1);u=i['bbox'][2]*i['bbox'][3]+bb[:,2]*bb[:,3]-intx;o.append((intx/np.maximum(u,1e-30)).max(initial=0))
 return np.array(o)[:,None]>=t
def wins(p,h):
 assert sha(p)==h
 with np.load(p,allow_pickle=False) as a:return a['winners']>=0
v=native('V');c=native('C');out={}
null={'P2E2':'b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5','P13E2':'9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23'}
for p,h in null.items():
 base=wins(P/(p+'-E10.npz'),A['pinned_asset_arrays'][p+'-E10.npz']);W={k:wins(S/(p+'-'+k+'.npz'),r['assets'][p+'-'+k+'.npz']) for k in ('V','C')};n=wins(D.parent/'dot-null-slot-20261222/private'/(p+'-null-scores.npz'),h)
 mx=np.array([y[p]['any'] for y in old])[:,None];ex=v&(mx<t);z=ex&W['V']&~base;clean=z&~c&~W['C']&~n
 assert np.array_equal(clean.sum(0),[q['gt'] for q in r['conditional_conversion'][p]['any_missing_t']['V_only_realized_vs_A_not_C_or_null']]);out[p]=(z,clean)
def cnt(m):
 return [{'gt':int(q.sum()),'scenes':len({str(old[i]['sc']) for i in np.flatnonzero(q)}),'classes':dict(Counter(old[i]['c'] for i in np.flatnonzero(q)))} for q in m.T]
print(json.dumps({'iou':r['iou'],'new_both_native_old_missing_V':cnt(out['P2E2'][0]&out['P13E2'][0]),'new_both_old_missing_V_vs_Craw_Cmature_and_null':cnt(out['P2E2'][1]&out['P13E2'][1]),'scored_result_sha256':sha(S/'result.json')},indent=2))
