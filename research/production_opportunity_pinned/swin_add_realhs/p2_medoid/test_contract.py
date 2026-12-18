"""Synthetic identity/law-of-motion and dispatch checks; no data, labels, GPU or queue edits."""
import os
import sys

import numpy as np

from fusion import P,RF,Box,medoid,capture
from regional import Member, proposals
import run


def corners(x,y,X,Y,score=.91,c=1):
    return Box(c,((x+X)*.5,(y+Y)*.5,X-x,Y-y),score)


def member(c,s,p,m=1.):
    return np.asarray((c,m,1,s,*p),dtype=np.float64)


def run_cases():
    # Epsilon, equal-weight medoid, held-out witness, duplicate-trajectory collapse.
    good=(.20,.20,.40,.40); other=(.24,.20,.44,.40); stock=corners(.22,.20,.42,.40)
    cl=[member(1,0,good,2),member(1,2,good,.5),member(1,12,other),member(1,26,good)]
    got,note,why=medoid(stock,cl)
    assert why=='changed' and got==corners(*good) and note['medoid_member']==[0,0]
    roles=[Member(int(r[3]),j,tr,ro,tuple(r[4:8]),float(r[1])) for j,(r,tr,ro) in enumerate(zip(
        cl,('A','A','RT1400','L'),('old','old','old','L')))]
    z,_,_=proposals(stock.xyxy,roles)
    assert z["MEDOID"]==good
    assert medoid(stock,[cl[i] for i in (0,1,3)])[2]=='old_trajectories_lt2'
    assert medoid(stock,cl[:-1])[2]=='no_witness'
    assert medoid(corners(*good),cl)[0]==corners(*good)
    assert medoid(stock,[*cl[:-1],member(1,26,other)])[0]==stock

    class Head:
        n_features_in_=32
        def predict(self,x):
            assert x.shape[1]==32
            return np.full(len(x),.85)

    # True native executable branch, with synthetic sources; proves selected identity,
    # absence of coordinate join even where C4 and WBF overlap, and decoupled bypass.
    bases=[[] for _ in range(20)]
    bases[0]=[corners(*good)]
    bases[12]=[corners(.215,.20,.415,.40)]
    c4=[corners(.60,.60,.75,.75,score=.8,c=3)]
    best=[corners(.02,.02,.11,.11,score=.3,c=2)]
    case=dict(additions=dict(C3=4,Best=4,C4=4),c4_nms=.7,best_weight=4,method="TransferExpanded")
    names=dict(r45f=[],r45b=[],irx=[],L=[corners(*good)],B=[])
    P._S.update(prepared={'synthetic':bases},ww=[1.]*20,
                native={'C3':{'synthetic':[]},'Best':{'synthetic':best},'C4':{'synthetic':c4}},
                r45={k:{'synthetic':v} for k,v in names.items()},
                jobs={'trial':(case,list(zip(names,(4,4,2,2,2))),.001,Head())})
    original=P.predict(('synthetic','trial'))[1]
    b,lineage=capture('synthetic','trial',True)
    assert b==original and len(b)==len(lineage)
    slots=[int(r[3]) for row,cl in zip(b,lineage) if row.category==1 for r in cl]
    assert slots[0]==26 and sorted(slots)==[0,12,26], slots
    # With C4 already in WBF, an actual bypass can still be selected if its mass is higher.
    assert set(x.category for x in b)=={1,2,3}
    original_again=P.predict(('synthetic','trial'))[1]
    assert original_again==original

    me=dict(id=run.ID,extra='full exact spec')
    p=dict(id='b-formal-synthetic')
    other=dict(id='some-later-job')
    f=dict(approval=run.APPROVAL,order_reservation_verified=True,after_b_formal_queue_id=p['id'])
    row=lambda s,z:dict(spec=z,status=s)
    assert run.precedents([row('done',p),row('running',me),row('queued',other)],f,me)['fifo_index']==1
    for bad in ([row('queued',p),row('running',me)],[row('running',me),row('done',p)],
                [row('done',p),row('running',me),row('running',other)]):
        try:run.precedents(bad,f,me)
        except AssertionError:pass
        else:raise AssertionError("bad predecessor accepted")
    print("PASS synthetic unmodified WBF/stable owner and actual TransferExpanded+NMS+Top100, P2 exact reference and guard")


if __name__=='__main__':
    run_cases()
