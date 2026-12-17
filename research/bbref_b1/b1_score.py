"""Apply one fixed-coordinate arm to the archived W0 and use the unchanged E05 path."""
import hashlib
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path.cwd()
RUN=ROOT/"runs/research"
HERE=Path(__file__).resolve().parent
PREV=RUN/"r28-k-local-response-20261216"
sys.path[:0]=[str(PREV),str(ROOT)]
import r28 as T
P=T.P

def main():
    P.HERE=HERE
    p0=RUN/"r24-a-20261215/parents.npz"
    p1=PREV/"matches.npz"
    assert hashlib.sha256(p0.read_bytes()).hexdigest()=="fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a"
    assert hashlib.sha256(p1.read_bytes()).hexdigest()=="9e5b39ff2bd3b1840f92f4ebc85efd3b063d8ef823149cbf235f57975a2a8861"
    d=P.R.initialize()
    gt,gcls,ix=T.gt_index(d)
    with np.load(p0) as z:
        assert d.stems==list(z["stems"]) and np.array_equal(d.dim,z["dims"])
        assert np.array_equal(d.s,z["confidence"]) and np.array_equal(d.cls,z["cls"])
        assert np.array_equal(np.array([r.ref.xywh for r in d.rows]),z["boxes"])
    old=np.asarray([r.ref.xyxy for r in d.rows])
    with np.load(HERE/"b1_boxes.npz") as z:
        assert d.stems==list(z["stems"]) and np.array_equal(old,z["base"])
        coords=z["xyxy"]
    assert coords.shape==(70000,4)
    assert P.legal(coords[(coords!=old).any(1)]).all()
    with np.load(p1) as z:
        base=z["W0"]
    assert base.shape==(len(gt),10)
    ap,mp,env,audit=P.score(d,coords,gt,ix)
    ref=d.ref_ap[:606]
    ap_main=ap.mean(0)
    delta=np.column_stack([ap_main.mean(1),ap_main])-ref
    met=P.paired_summary(delta)
    rep={}
    for k in (8,9):
        p,q=base[:,k],mp[:,k]
        g=(p<0)&(q>=0); l=(p>=0)&(q<0); r=(p>=0)&(q>=0)&(p!=q)
        rep[f"AP{50+5*k}"]=dict(gt_rescues=int(g.sum()),gt_damages=int(l.sum()),gt_reassign=int(r.sum()),
                                by_class={c:[int((f&(gcls==j)).sum()) for f in (g,l,r)]
                                          for j,c in enumerate(P.R.CLASSES)})
    gates=dict(point=bool(delta[0,0]>=.10),paired95=bool(met["ci95"][0][0]>0),
               folds=bool((delta[601:606,0]>0).sum()>=4))
    P.emit("result.json",dict(REF=ref[0],B1=np.r_[ap_main[0].mean(),ap_main[0]],delta=met,
                              matching=rep,metric_order=["mAP50-95"]+[f"AP{k}" for k in range(50,100,5)],
                              gates=gates,passed=all(gates.values()),per_class=audit["per_class"]))
    np.savez_compressed(HERE/"matches.npz",REF=base,B1=mp,AP_B1=ap)
    print("B1:",gates,delta[0,0],flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1): main()

