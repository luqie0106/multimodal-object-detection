#!/usr/bin/env python3
"""No-fit native occupancy certificate; preserve the old score and all other rows.

This is an isolated CPU prototype. Run --smoke or pass one private frame as JSON
on stdin. Do not use this as a repository scorer: compare its neutral output to
the frozen pool's authoritative terminal replay before any evaluation.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from math import isfinite
import argparse
import json
import struct
import sys
import time

CUTOFF=struct.unpack("f",struct.pack("f",.001))[0] # original postproc_eval
LINK_IOU=.75  # original WBF association
OWN_MARGIN=.03  # preregister before reading evaluation labels/results
K_RAW=2
K_OFFERS=24
CAP=100


@dataclass(frozen=True)
class Carrier:
    # oid follows immutable input order, even if the score ties.
    oid: str
    category: int
    xywh: tuple[float,float,float,float]  # original normalized center format
    score: float  # existing terminal decision score, not donor score


@dataclass(frozen=True)
class Raw:
    family: str  # independence group (Co-DETR B+L are one group)
    route: str   # exactly one endpoint/view; no mixed-view occupancy witness
    rank: int    # immutable pre-NMS archive row ID, not rank after NMS
    category: int
    xywh: tuple[float,float,float,float]
    score: float # valid base-source confidence; never copied to Carrier
    query: int | None = None


def corners(a):
    x,y,w,h=a
    return x-w/2,y-h/2,x+w/2,y+h/2


def overlap(a,b):
    ax,ay,aX,aY=a; bx,by,bX,bY=b
    n=max(0.,min(aX,bX)-max(ax,bx))*max(0.,min(aY,bY)-max(ay,by))
    u=(aX-ax)*(aY-ay)+(bX-bx)*(bY-by)-n
    return n/u if u>0 else 0.


def valid(xywh,score,cat):
    x,y,w,h=xywh
    # Match official Box.valid_box semantics; no fit or clipping of a donor.
    return 0<=cat<12 and all(map(isfinite,(*xywh,score))) and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1 and 0<=score<=1


def _nms(rows,threshold,cap):
    """Return exact stable terminal priority and the directly witnessed blockers."""
    by=defaultdict(list)
    for x in rows: by[x.category].append((x,corners(x.xywh)))
    kept=[]; block={}
    # Mirrors repository r9 NMS class loop, then stable global score order.
    for cat in {x.category for x in rows}:
        parent=[]
        for x,z in sorted(by[cat],key=lambda tu:-tu[0].score):
            winner=next((u for u,p in parent if overlap(z,p)>threshold),None)
            if winner is not None:
                block[x.oid]=winner.oid
            else:
                parent.append((x,z))
                if x.score>CUTOFF:kept.append(x)
    ranked=sorted(kept,key=lambda r:-r.score)
    return ranked[:cap],block,ranked


def _certificate(p,q,raw,threshold):
    """Reciprocal two-mode occupancy across distinct detector families."""
    pp,qq=corners(p.xywh),corners(q.xywh)
    # Jaccard triangle: an ownership difference cannot exceed 1-IoU(p,q).
    # Skip the region that mathematically cannot pass the absolute .03 margin.
    if 1.-overlap(pp,qq)+1e-12<OWN_MARGIN: return None
    options=defaultdict(lambda:[[],[]])
    for x,z in raw:
        i,j=overlap(pp,z),overlap(qq,z)
        if i>=LINK_IOU and i-j>=OWN_MARGIN:
            options[(x.family,x.route)][0].append((i-j,i,x.rank,x,z))
        if j>=LINK_IOU and j-i>=OWN_MARGIN:
            options[(x.family,x.route)][1].append((j-i,j,x.rank,x,z))

    def by_match(z):return (-z[0],-z[1],z[2])
    contenders=[]
    for (family,route),(picks_p,picks_q) in sorted(options.items()):
        for a in sorted(picks_p,key=by_match)[:K_RAW]:
            for b in sorted(picks_q,key=by_match)[:K_RAW]:
                u,v=a[3],b[3]
                if u.rank==v.rank or (u.query is not None and v.query is not None and u.query==v.query):
                    continue
                if overlap(a[4],b[4])>threshold:
                    continue
                contenders.append((u,v,a[4],b[4]))
    best=None
    for (a,b,aa,bb),(c,d,cc,dd) in combinations(contenders,2):
        if a.family==c.family:continue
        diagonal=min(overlap(aa,cc),overlap(bb,dd))
        anti=max(overlap(aa,dd),overlap(bb,cc))
        if diagonal<LINK_IOU or diagonal-anti<OWN_MARGIN:continue
        for donor,box in ((b,bb),(d,dd)):
            # Preserve p's geometry exactly. q must take a verified same-mode
            # native box. Donor confidence never transfers to its credit ticket.
            if overlap(pp,box)>threshold:continue
            key=(-diagonal+anti, -overlap(qq,box), donor.family, donor.route, donor.rank)
            if best is None or key<best[0]:
                best=(key,donor,(a,b,c,d),diagonal,anti)
    return best


def release(rows,raw,threshold,*,cap=CAP,expected_ids=None):
    """At most one release. Unrelated rows are exactly unchanged or no action."""
    if not 0<threshold<1 or not 0<cap<=100:raise ValueError("invalid terminal recipe")
    if len({x.oid for x in rows})!=len(rows) or not all(valid(x.xywh,x.score,x.category) for x in rows):
        raise ValueError("raw upstream rejected: missing or ambiguous carrier ID")
    if len({(x.route,x.rank) for x in raw})!=len(raw) or not all(
        valid(x.xywh,x.score,x.category) and x.family and x.route and x.rank>=0
        and (x.query is None or x.query>=0) for x in raw
    ):
        raise ValueError("raw upstream rejected: invalid/duplicate exact native ID")
    by_raw=defaultdict(list)
    for x in raw:
        if x.score>CUTOFF:by_raw[x.category].append((x,corners(x.xywh)))
    n0,block,_=_nms(rows,threshold,cap)
    prior=[x.oid for x in n0]
    if expected_ids is not None and list(expected_ids)!=prior:
        raise ValueError("unsupported recipe: neutral stable terminal identities differ")
    row_by_id={x.oid:x for x in rows}
    priority={cat:i for i,cat in enumerate({x.category for x in rows})}
    original={x.oid:i for i,x in enumerate(rows)}
    def key(x):return (-x.score,priority[x.category],original[x.oid])
    seen=set(prior)
    officers=0
    diag={"checked":0,"certified":0,"fallback_nonlocal":0,"fallback_no_capacity":0}
    for q in sorted((x for x in rows if x.oid in block and x.score>CUTOFF),key=key):
        if block[q.oid] not in seen:
            continue
        canonical=sorted((*n0,q),key=key)[:cap]
        if q.oid not in {x.oid for x in canonical}:
            diag["fallback_no_capacity"]+=1
            continue
        if officers>=K_OFFERS:break
        officers+=1
        diag["checked"]+=1
        p=row_by_id[block[q.oid]]
        if p.category!=q.category:raise AssertionError("class-aware NMS witness corrupted")
        certificate=_certificate(p,q,by_raw[q.category],threshold)
        if certificate is None:continue
        _,donor,witness,diagonal,anti=certificate
        diag["certified"]+=1
        replacement=replace(q,xywh=donor.xywh)
        changed_in=[replacement if x.oid==q.oid else x for x in rows]
        actual,_,_= _nms(changed_in,threshold,cap)
        actual_ids=[x.oid for x in actual]
        if actual_ids!=[x.oid for x in canonical]:
            diag["fallback_nonlocal"]+=1
            continue  # q indirectly suppresses/reinstates something else; not surgery
        assert all(row_by_id[x.oid]==x for x in actual if x.oid!=q.oid)
        assert next(x for x in actual if x.oid==q.oid).score==q.score
        return actual,dict(diag,action="release",blocker=p.oid,carrier=q.oid,
            old_score=q.score,donor=f"{donor.family}/{donor.route}/{donor.rank}",
            opposite_scores_from_donors_ignored=True,diagonal=diagonal,anti=anti,
            witness=[(x.family,x.route,x.rank,x.query) for x in witness],
            dropped=[x for x in prior if x not in set(actual_ids)])
    return n0,dict(diag,action="identity")


def same_ticket_control(rows,raw,threshold,active,receipt,*,cap=CAP):
    """Match active q, rank and downstream seats; select donor by geometry only.

    Identical returns are counted, not excluded from the comparison. It tests
    native donor choice on the same action set, not causal 2×2 action selection.
    """
    if receipt["action"]!="release":return active,False
    ids={z.oid:z for z in rows}
    p,q=ids[receipt["blocker"]],ids[receipt["carrier"]]
    pp,qq=corners(p.xywh),corners(q.xywh)
    offers=[]
    for donor in raw:
        if donor.category!=q.category or donor.score<=CUTOFF:continue
        z=corners(donor.xywh)
        u,v=overlap(qq,z),overlap(pp,z)
        if u>=LINK_IOU and v<=threshold and u-v>=OWN_MARGIN:
            offers.append((-u,donor.family,donor.route,donor.rank,donor))
    if not offers:return active,False
    z=min(offers,key=lambda x:x[:4])[-1]
    proposal=replace(q,xywh=z.xywh)
    alt,_,_=_nms([proposal if r.oid==q.oid else r for r in rows],threshold,cap)
    if [x.oid for x in alt]!=[x.oid for x in active]:return active,False
    return alt,alt!=active


def smoke():
    start=time.perf_counter();clock=time.process_time()
    def r(n,cat,x,score):return Carrier(n,cat,(x,.5,.35,.3),score)
    def z(g,rank,x,score):return Raw(g,g+"0",rank,0,(x,.5,.35,.3),score,rank)
    p,q=r("stock_winner",0,.5,.93),r("credited_suppressed",0,.508,.72)
    other,tail=r("unrelated",1,.32,.82),r("tail",2,.1,.16)
    rows=[p,q,other,tail]
    raw=[z("D",0,.500,.35),z("D",1,.524,.14),z("R",0,.5005,.81),z("R",1,.5245,.64)]
    base,_,_=_nms(rows,.9,3); baseline=[x.oid for x in base]
    out,report=release(rows,raw,.9,cap=3,expected_ids=baseline)
    assert [x.oid for x in out]==[p.oid,other.oid,q.oid] and report["dropped"]==[tail.oid]
    assert out[0] is p and out[1] is other and out[2].score==q.score and out[2].score not in [w.score for w in raw]
    assert out[2].xywh in (raw[1].xywh,raw[3].xywh)
    # A third family proposes a closer q box but not a dual-occupancy pair.
    ctr,diff=same_ticket_control(rows,[*raw,z("E",0,.521,.52)],.9,out,report,cap=3)
    assert diff and [x.oid for x in ctr]==[x.oid for x in out]
    assert ctr[2].xywh[0]==.521 and ctr[2].score==q.score
    # Two routes of one family do not count as separate corroboration.
    copied=[replace(x,family="D") for x in raw]
    assert release(rows,copied,.9,cap=3)[0]==base
    # Same admitted route and same decoder query cannot serve both identities.
    shared=[replace(x,query=0) if x.family=="R" else x for x in raw]
    assert release(rows,shared,.9,cap=3)[0]==base
    # Low original credit cannot jump the global cutoff even with perfect evidence.
    low=[p,replace(q,score=.12),other,tail]
    assert release(low,raw,.9,cap=3)[0]==base
    # q's alternative would eliminate an independently retained same-class row.
    # Correct conservative replay rejects the non-local swap.
    bad=[*rows,r("separate_early",0,.5415,.81)]
    old_bad,_,_=_nms(bad,.9,4)
    _,st=release(bad,raw,.9,cap=4)
    assert st["fallback_nonlocal"]==1 and st["action"]=="identity"
    # Fully tied unrelated scores still retain neutral terminal order.
    tie=[r("b",7,.2,.5),r("a",3,.3,.5)]
    t0,_,_=_nms(tie,.9,2)
    assert release(tie,[],.9,cap=2,expected_ids=[x.oid for x in t0])[0]==t0
    print(json.dumps({"passed":True,"cases":7,"original":[x.oid for x in base],
      "modified":[x.oid for x in out],"certificate":report,
      "same_ticket_control_moves_donor":diff,"nonlocal_counterfactual":st,"cpu_s":time.process_time()-clock,
      "wall_s":time.perf_counter()-start,"gpu":False},indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--smoke",action="store_true")
    q=p.parse_args()
    if q.smoke:smoke()
    else:
        v=json.load(sys.stdin)
        rows=[Carrier(**dict(x,xywh=tuple(x["xywh"]))) for x in v["carriers"]]
        raw=[Raw(**dict(x,xywh=tuple(x["xywh"]))) for x in v["raw"]]
        answer,note=release(rows,raw,float(v["threshold"]),expected_ids=v["stock_ids"])
        geo,changed=same_ticket_control(rows,raw,float(v["threshold"]),answer,note)
        json.dump(dict(carriers=list(map(asdict,answer)),receipt=note,
                       same_ticket_control=list(map(asdict,geo)),control_differs=changed),
                  sys.stdout,indent=2,allow_nan=False)
        print()
