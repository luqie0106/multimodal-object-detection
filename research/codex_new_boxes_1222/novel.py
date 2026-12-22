"""Localize the secondary new-scene direction, keeping all E05 rules unchanged."""
import numpy as np
from box_score import D,S,ground,beat
from audit import load_ledger
import e05_competition_eval as E

folder = D/'out/vote/single'
BA,stems,gt,w,n,novel = ground(np,E)
rows = load_ledger(stems,gt)
sub = {s:gt[s] for s in stems if s in novel}
assert len(sub)==145
nov = np.array([r['s'] in novel for r in rows])
cls = np.array([E.CLASSES.index(r['c']) for r in rows])[nov]
sc = np.array([r['sc'] for r in rows])[nov]
scenes,idx = np.unique(sc,return_inverse=True)
arm={}
hits={}
for k in ('O','V'):
    bank=S.gz(folder/(k+'.json.gz'))
    pred={s:[E.Box(int(c),tuple(q[:4]),q[4]) for c,*q in bank[s]] for s in sub}
    metric=E.score_competition(sub,pred)
    z=np.load(folder/(k+'.npz'))
    assert abs(100*metric['mAP50-95']-z['ap'][606,0])<1e-8
    hits[k]=z['winners'][nov]>=0
    arm[k]=[100*metric['per_class'][c]['AP50-95'] for c in E.CLASSES]
delta = np.array(arm['V'])-arm['O']
net=hits['V'].astype(int)-hits['O']
by_scene = np.stack([np.bincount(idx,weights=t,minlength=len(scenes)) for t in net.T],1)
boot = np.random.default_rng(46).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),1000)@by_scene
out = dict(images=len(sub),scenes=len(scenes),gt=len(cls),by_class=arm,delta_pp=delta.tolist(),
           class_counts=np.bincount(cls,minlength=12).tolist(),
           minus_top_contribution=(delta.sum()-delta.max())/12,net=net.sum(0).tolist(),
           gain=(net>0).sum(0).tolist(),loss=(net<0).sum(0).tolist(),
           net_scene_ci95=np.quantile(boot,[.025,.975],axis=0).tolist(),
           class_net=[net[cls==k].sum(0).tolist() for k in range(12)])
S.emit(folder/'novel.json',out)
print('novel',out['gt'],out['scenes'],out['delta_pp'],out['net'],beat())
