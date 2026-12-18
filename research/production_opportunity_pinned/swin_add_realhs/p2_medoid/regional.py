"""P2 fixed-seat, label-free regional geometry. No dependencies or data loading."""
from collections import Counter
from dataclasses import dataclass, replace
from itertools import accumulate
from math import fsum, isfinite

THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))
ARMS = ("REF_LB", "MEAN", "MEDOID", "REGION")


def valid(b):
    return len(b) == 4 and all(isfinite(x) and 0 <= x <= 1 for x in b) and b[0] < b[2] and b[1] < b[3]


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def intersection(a, b):
    return max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0., min(a[3],b[3])-max(a[1],b[1]))


def iou(a, b):
    i = intersection(a,b)
    return i/(area(a)+area(b)-i)


def agreement(b, witnesses):
    scores=(iou(b,w) for w in witnesses)
    return sum(sum(value >= t for t in THRESHOLDS) for value in scores)


def close_box(a,b):
    # Only used for audit labels/unchanged writeback, never to join members.
    return max(abs(x-y) for x,y in zip(a,b)) <= 1e-12


def _max_rect(grid, xs, ys, eps):
    """Maximum area-weighted subrectangle in O(ny^2 nx); lexicographic corners at ties."""
    ny,nx=len(ys)-1,len(xs)-1
    leader, high, selected=None,float('-inf'),float('-inf')
    for a in range(ny):
        columns=[0.]*nx
        for b in range(a,ny):
            line=grid[b]
            columns=[u+v for u,v in zip(columns,line)]
            prefix,low,lo=0.,0.,0
            for j,z in enumerate(columns,1):
                prefix+=z
                value=prefix-low
                coords=(xs[lo],ys[a],xs[j],ys[b+1])
                high=max(high,value)
                if leader is None or high-selected > eps or (high-value <= eps and coords < leader):
                    leader,selected=coords,value
                if prefix < low-eps:  # preserve earliest lower x for numerical ties
                    low,lo=prefix,j
    return leader


def regional_rect(boxes):
    """p=mean member indicator; maximize integral_R p / (area(R)+integral p-integral_R p)."""
    boxes=tuple(boxes)
    if not boxes or not all(valid(b) for b in boxes):
        raise ValueError("regional_rect needs valid normalized member rectangles")
    xs=sorted({x for b in boxes for x in (b[0],b[2])})
    ys=sorted({y for b in boxes for y in (b[1],b[3])})
    dx=tuple(b-a for a,b in zip(xs,xs[1:]))
    dy=tuple(b-a for a,b in zip(ys,ys[1:]))
    xm={x:i for i,x in enumerate(xs)}
    ym={y:i for i,y in enumerate(ys)}
    diff=[[0]*len(xs) for _ in ys]
    for l,t,r,b in boxes:
        l,r,t,b=xm[l],xm[r],ym[t],ym[b]
        diff[t][l]+=1;diff[t][r]-=1;diff[b][l]-=1;diff[b][r]+=1
    counts=[]
    for j,line in enumerate(diff[:-1]):
        if j:
            for i in range(len(xs)): line[i]+=diff[j-1][i]
        counts.append(tuple(accumulate(line[:-1])))
    cells=tuple(tuple(x*y for x in dx) for y in dy)
    supported=tuple(tuple(a*u/len(boxes) for a,u in zip(line,count)) for line,count in zip(cells,counts))
    A=fsum(map(fsum,supported))
    eps=1e-12*A
    q=0.
    for _ in range(64):
        grid=tuple(tuple((1+q)*s-q*a for s,a in zip(ps,ca)) for ps,ca in zip(supported,cells))
        r=_max_rect(grid,xs,ys,eps)
        # Re-evaluate the one nominated rectangle directly on original boxes.
        I=fsum(intersection(r,b) for b in boxes)/len(boxes)
        denominator=area(r)+A-I
        value=I/denominator
        if (value-q)*denominator <= eps:
            return r
        q=value
    raise ArithmeticError("regional ratio solver did not converge; no approximate box emitted")


@dataclass(frozen=True)
class Member:
    slot: int
    ordinal: int       # position in the true traced cluster, not an invented query ID
    trajectory: str    # verified checkpoint/training lineage; same trajectory views collapse
    role: str          # 'old', 'L', 'B'
    box: tuple
    mass: float        # existing WBF slot weight × entering native score


def proposals(reference, members, *, reference_admission=None):
    """Old trajectories form all alternatives. The mature reference is not a new proposal."""
    members=tuple(members)
    best={}
    for m in members:
        if not m.trajectory or m.role not in ("old","L","B") or not isfinite(m.mass) or m.mass<=0:
            raise ValueError("unverified or invalid exact WBF member")
        k=("old",m.trajectory) if m.role=="old" else (m.role,)
        if k not in best or (-m.mass,m.slot,m.ordinal)<(-best[k].mass,best[k].slot,best[k].ordinal):
            best[k]=m
    old=tuple(sorted((m for m in best.values() if m.role=="old"),key=lambda x:(x.slot,x.ordinal)))
    witness=tuple(best[k].box for k in (("L",),("B",)) if k in best)
    raw=(reference,)*3
    got=(reference,)*3
    audit=Counter(constructed_trajectories=len(old),witnesses=len(witness))
    audit[f"witness_{len(witness)}"]=1
    if not old or not witness:
        audit["pure_or_unwitnessed"]=1
    elif len(old)<2:
        audit["old_trajectory_lt2"]=1
    else:
        # Existing seats are judged by the mature evaluator's native xywh rule.
        # Its original corners (including representational boundary rounding) are used as-is.
        if not (valid(reference) if reference_admission is None else reference_admission()):
            raise ValueError("invalid original selected seat by mature evaluator")
        if not all(valid(m.box) for m in members):
            raise ValueError("invalid exact WBF member geometry")
        audit["eligible"]=1
        mass=fsum(m.mass for m in old)
        mean=tuple(fsum(m.mass*m.box[k] for m in old)/mass for k in range(4))
        support=tuple(m.box for m in old)
        medoid=max(old,key=lambda m:fsum(iou(m.box,b) for b in support)).box
        region=regional_rect(support)
        raw=(mean,medoid,region)
        prior=agreement(reference,witness)
        out=[]
        for arm,box in zip(ARMS[1:],raw):
            if not valid(box):
                raise ValueError("invalid new geometry; never clip or alter")
            delta=agreement(box,witness)-prior
            moved=not close_box(box,reference)
            audit[arm+"_proposed"]=int(moved)
            audit[arm+"_strict_gate"]=int(delta>0)
            audit[arm+"_witness_gain"]=delta
            audit[arm+"_emitted"]=int(moved and delta>0)
            out.append(box if moved and delta>0 else reference)
        got=tuple(out)
        audit["raw_REGION_eq_MEAN"]=int(close_box(region,mean))
        audit["raw_REGION_eq_MEDOID"]=int(close_box(region,medoid))
        audit["raw_REGION_new_geometry"]=int(not any(close_box(region,m.box) for m in members))
    return dict(zip(ARMS,(reference,*got))), dict(zip(ARMS[1:],raw)), audit


def frame(capture, trajectory_by_slot, swin_slots=(25,26), *, reference_admission=None):
    """Read the actual vote_geometry.capture output. No GT, scorer, association or reranking here.

    Exact selected ranked-row identity is preserved. Supplied trajectory map must be sealed by
    the caller from the existing bank receipts, not inferred from slot text or geometry.
    """
    stock,ranked,kinds,owners,clusters=capture
    if len(ranked)!=len(kinds) or len(ranked)!=len(owners):
        raise ValueError("membership alignment missing")
    if len(swin_slots)!=2 or set(trajectory_by_slot)&set(swin_slots):
        raise ValueError("constructor and held witnesses must use disjoint slots")
    inds={id(b):j for j,b in enumerate(ranked)}
    if len(inds)!=len(ranked):
        raise ValueError("ambiguous immutable row identity")
    predictions={a:[] for a in ARMS}
    audit=Counter()
    for b in stock:
        p=inds[id(b)]  # exactly the already selected object; no xy/IoU/rank fuzzy join
        predictions["REF_LB"].append(b)
        if kinds[p]!=0:
            audit["native_bypass_preserved"]+=1
            for a in ARMS[1:]: predictions[a].append(b)
            continue
        j=owners[p]
        if j is None or not 0<=j<len(clusters):
            raise ValueError("selected WBF row lacks its exact cluster")
        members=[]
        for k,r in enumerate(clusters[j]):
            slot=int(r[3])
            if float(slot)!=float(r[3]) or b.category!=int(r[0]):
                raise ValueError("corrupt native WBF trace")
            role=("L","B")[swin_slots.index(slot)] if slot in swin_slots else "old"
            identity=role if role!="old" else trajectory_by_slot[slot]
            members.append(Member(slot,k,identity,role,tuple(map(float,r[4:8])),float(r[1])))
        admitted=None if reference_admission is None else lambda: reference_admission(b)
        z,_,d=proposals(b.xyxy,members,reference_admission=admitted)
        audit.update(d)
        for a in ARMS[1:]:
            x,y,X,Y=z[a]
            predictions[a].append(b if z[a]==b.xyxy else replace(b,xywh=((x+X)*.5,(y+Y)*.5,X-x,Y-y)))
    return predictions,dict(audit)
