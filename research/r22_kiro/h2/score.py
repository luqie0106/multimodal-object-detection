"""Frozen H2 evaluation only. Never fits anything or consumes a replacement bank."""
import sys
from pathlib import Path
from contract import *
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'h1'))
import transfer as H
from r22 import features
import joblib
import numpy as np
from collections import Counter

def run():
    admitted=H.read(OUT/'export.json')
    fx=OUT/'XFinal-H-edge.pt'
    assert admitted['passed'] and admitted['images_verified']==600 and admitted['sidecar_sha']==sha(fx)
    assert admitted['source']==src() and admitted['old_bank']==BANK_SHA[-1]
    assert tuple(map(sha,BANKS))==BANK_SHA and sha(ANN)==ANN_SHA
    lock=H.read(H1/'heads.json')
    assert lock['model_sha']==sha(H1/'heads.joblib')==HEAD_SHA
    heads=joblib.load(H1/'heads.joblib')
    # R20 had an RFH alias to H600-selected Best; H2 pins fixed Final only.
    H.C.RFH=BANKS[1]
    d=H.setup(H.C.Domain('H',transfer=True))
    assert d.info['paths']=={str(p):s for p,s in zip(BANKS,BANK_SHA)} and len(d.stems)==600
    assert sum(map(len,d.gt.values()))==4028
    ground_scene=H.read(H.C.SCENES)['scene_groups']
    train_scene={k:{ground_scene[s] for s in H.C.image_set(H.C.SPLITS[k])} for k in ('A','B')}
    actual=np.asarray([ground_scene[s] for s in d.stems])
    W,where,strata,scenes=H.weights(d)
    assert all(np.array_equal(np.isin(actual,list(train_scene[k])),strata[k]) for k in ('A','B'))
    x0,edge=features(d,'H',raw_path=BANKS[2],edge_path=fx)
    assert edge['joined']==sum((r.a[:,3]==2).any() for r in d.rows)
    x=H.matrix(d,'H',x0,BANKS)
    raw={k:v.predict(x if k=='R22-R' else d.s) for k,v in heads.items()}
    assert all(np.isfinite(v).all() for v in raw.values())
    score={'W0':d.s,**{k:np.sqrt(d.s*np.clip(v,.001,1)) for k,v in raw.items()}}
    np.savez_compressed(OUT/'scores.npz',image=np.asarray([r.stem for r in d.rows]),
                        box=np.asarray([r.ref.xywh for r in d.rows]),category=d.cls,**score)
    arms={}
    for k,v in score.items():
        pred={s:[] for s in d.stems}
        for row,q in zip(d.rows,v):
            pred[row.stem].append(H.Box(row.ref.category,row.ref.xywh,float(q)))
        arms[k]=H.assess(d,pred,W,where)
        H.info('score',k,arms[k][0][0].tolist())
    assert np.max(abs(arms['monotone'][0]-arms['W0'][0]))<1e-8
    obs={k:H.compare(v,arms['W0'],where,scenes) for k,v in arms.items()}
    inc=H.compare(arms['R22-R'],arms['monotone'],where,scenes)
    for z in [*obs.values(),inc]:
        for k,m in strata.items():z[k].update(scenes=len(set(scenes[m])),images=int(m.sum()))
        z['overall']['images']=600
    m=obs['R22-R']['overall']
    v=m['delta_pp']
    ci=m['ci95_pp'][0]
    gate=dict(delta=bool(v[0]>=.10),ci_lower=bool(ci[0]>0),AP50=bool(v[1]>=-.10),vs_monotone=bool(inc['overall']['delta_pp'][0]>0))
    q=np.asarray(lock['quantiles'])
    over=np.asarray([d.rank[i]>lock['rank_max'][str(c)] for i,c in enumerate(d.cls)])
    old=H.read(H1/'result.json')['diagnostics']
    diag=dict(B_quantiles=q,H1_quantiles=old['quantiles'],H2_quantiles=np.quantile(x,[0,.01,.5,.99,1],axis=0),
              H2_share_outside_B=((x<q[0])|(x>q[-1])).mean(0),
              abs_rank_exceed_by_class={name:[int((over & (d.cls==i)).sum()),int((d.cls==i).sum())]
                                       for i,name in enumerate(H.CLASSES)},
              member_patterns=Counter(''.join(str(int(v)) for v in row) for row in x[:,1:4]),
              clip_rate={k:[float((u<.001).mean()),float((u>1).mean())] for k,u in raw.items()},
              no_seat_change=True)
    report('result.json',dict(phase='H2 only',source=src(),model_sha=HEAD_SHA,metrics=H.NAMES,classes=list(H.CLASSES),
           H=d.info,edge=edge,arms=obs,increment_over_monotone=inc,diagnostics=diag,gate=gate,
           verdict='pass' if all(gate.values()) else ('target_lift_excluded' if ci[1]<.10 else 'stop_no_pass'),
           scores_sha=sha(OUT/'scores.npz')))

if __name__=='__main__':
    run()
