"""Check whether small-object geometric changes persist under scene resampling."""
import sys,json
from pathlib import Path
run=Path(__file__).resolve().parent
sys.path.insert(0,str(run.parent/'ema1212'))
import score as S
import numpy as np
import r15_score as P,r38_r39_evaluate as E
from research.r45 import evaluate as Ev
spec=P.read(S.root/'mmd_r38_r39_v16.json')
folds=P.read(Ev.checked(S.root,spec['folds']))['folds']
scene={r['stem']:r['scene'] for rows in folds for r in rows}
stems=list(scene)
scenes=sorted(set(scene.values()))
truth,_=E.truth_inputs(S.root,spec,stems)
draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)
def best(path):
    bank=E.unpack(P.read(path/'final_ema_h600_nms70_top100.json')['rows'])
    return np.array([(scenes.index(scene[s]),1024*min(g.xywh[2:]),max((S.iou(g.xyxy,b.xyxy) for b in bank[s] if b.category==g.category),default=0))
        for s in stems for g in truth[s]])
sid,L,x=best(S.ec/'final_export').T
for arm in sys.argv[1:]:
    y=best(run/arm)[:,2]
    result={}
    for tag,m in [('lt16',L<16),('lt32',L<32),('ge32',L>=32)]:
        diff=np.stack([y-x,*[(y>=t)*1.-(x>=t) for t in (.75,.9,.95)]],axis=1)[m]
        by=np.zeros((len(scenes),5))
        np.add.at(by,sid[m].astype(int),np.column_stack([np.ones(len(diff)),diff]))
        b=draws@by
        ci=np.percentile(100*b[:,1:]/b[:,:1],[2.5,97.5],axis=0)
        result[tag]={k:[float(v),*bounds.tolist()] for k,v,bounds in zip(['mean_best_iou_x100','cov75_pp','cov90_pp','cov95_pp'],100*diff.mean(0),ci.T)}
    print(arm,result['lt32'],flush=True)
    S.write(run/arm/'geometry.json',result)
