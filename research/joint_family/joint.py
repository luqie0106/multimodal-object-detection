"""Preparation-only API: constrained joint family votes and separate coordinate dose."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import fsum,isclose,isfinite
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'vote_geometry'))
import prototype as base

CORE_SHA='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
PARENT='19013cfa55387b65a02e4afc04aad1615dcb2256'
U='mAP50-95'
POOLS=('P2E2','P13E2')
FAMILIES=tuple(dict.fromkeys(base.MATURE_FAMILY))
BASE_PATTERN=(
    (-1,-1, 0, 0, 0, 1, 1), (0, 0,-1,-1, 1, 0, 1),
    (0,-1, 1, 0,-1, 1, 0),(-1, 0, 0, 1,-1, 0, 1),
    (1, 0,-1, 1, 0,-1, 0),(0, 1, 0,-1, 1, 0,-1),
)
LOCAL=('SHARED-HALF','MASS-CAP')
YOLO_PARENTS=((0,2,5),(1,11),(3,4),(7,8,9,10)) # verified original R14 checkpoint groups
LT_SLOTS=tuple(base.MATURE_NAMES.index(n) for n in ('R45Final','R45Best'))
PILOT_N_SCENES=108
PILOT_TAG='joint-family-v1:20261218:scene-screen'

BLIND_SEED='joint-family-v1:20261218:equal-mass-blind'

def _rank(rows):
    a=[[Fraction(v) for v in r] for r in rows]; count=0
    for j in range(len(a[0])):
        k=next((i for i in range(count,len(a)) if a[i][j]),None)
        if k is None: continue
        a[count],a[k]=a[k],a[count]
        a[count]=[v/a[count][j] for v in a[count]]
        for i in range(count+1,len(a)):
            q=a[i][j]; a[i]=[v-q*w for v,w in zip(a[i],a[count])]
        count+=1
    return count

def plan(prior):
    """Map pre-fixed 6 basis rows onto the rank of the seven published discovery sensitivities.

    The prior 20 evaluations are fully retained in the plan ledger. In particular,
    old G arms establish the same-dose comparator and old REF establishes scale;
    only one-direction vote deltas order the axes. Prior revealed reserve scores
    are NOT consumed as inputs. W-LT on reserve is a frozen comparator, not a seed.
    """
    s=prior['result']['discovery']['scores']
    if tuple(s)!=POOLS:raise ValueError('wrong historical score pools')
    want={'REF','G_TARGET','G_BLIND',*(f'W-{g}' for g in FAMILIES)}
    if any(set(bank)!=want for bank in s.values()):raise ValueError('requires all 20 old frozen scores')
    ledger={p:{a:{'map_pct':x['metrics_pct'][U],
                   'delta_pp':x['comparison']['REF']['delta_pp'][U]} for a,x in bank.items()}
            for p,bank in s.items()}
    rank=sorted(FAMILIES,key=lambda g:(-fsum(ledger[p]['W-'+g]['delta_pp'] for p in POOLS),g))
    if _rank(BASE_PATTERN)!=6:raise AssertionError('family budget coordinates not spanned')
    v={}
    for i,d in enumerate(BASE_PATTERN,1):
        for sign,k in [(1,'+'),(-1,'-')]:v[f'D{i}{k}']={f:sign*x/4. for f,x in zip(rank,d)}
    for i,j in [(1,2),(3,4)]:
        v[f'I{i}+{j}']={f:(a+b)/4. for f,a,b in zip(rank,BASE_PATTERN[i-1],BASE_PATTERN[j-1])}
    # Same physical donors/receivers at .25, .50, and 1 total tickets both ways.
    for factor,t in [(.5,'low'),(2.,'high')]:
        for sign,x in [(1,'+'),(-1,'-')]:
            v[f'D1{x}-{t}']={f:sign*factor*z/4. for f,z in zip(rank,BASE_PATTERN[0])}
    if len({tuple(vv[f] for f in FAMILIES) for vv in v.values()})!=18:raise AssertionError('duplicated joint configurations')
    for vec in v.values():
        if sum(vec.values())!=0 or max(map(abs,vec.values()))>.5 or fsum(max(0,x) for x in vec.values())>1:
            raise AssertionError('allocation outside frozen equality/simplex window')
        if sum(x!=0 for x in vec.values())<3:raise AssertionError('single-axis family rerun')
    votes={k:dict(family=d,intra=None,kind='inter') for k,d in v.items()}
    for family in ('YOLO-views','LT-snapshots'):
        for sign,x in [(1,'+'),(-1,'-')]:
            votes[f'{family}{x}']=dict(family={f:0. for f in FAMILIES},
               intra=dict(kind=family,dose=sign*.25),kind='intra')
    assert len(votes)==22
    return dict(previous_commit=PARENT,old_discovery_ledger=ledger,rank=rank,spent_reserve=True,
                basis_rank=6,votes=votes,geometry=list(LOCAL),selection_order_vote=list(votes),
                selection_order_geometry=list(LOCAL))

def pilot_partition(discovery,scenes):
    g=sorted(set(scenes[s] for s in discovery),key=lambda x:(
        sha256(repr((PILOT_TAG,x)).encode()).digest(),str(x)))
    if len(g)!=182:raise ValueError('unexpected frozen discovery scene split')
    yes=set(g[:PILOT_N_SCENES])
    return tuple(s for s in discovery if scenes[s] in yes),tuple(s for s in discovery if scenes[s] not in yes)

def promote_pilot(configs,mean_delta):
    """The only stage-control selection: top 3 inter + top 1 intra, by mean mAP."""
    if set(configs)!=set(mean_delta) or any(not isfinite(x) for x in mean_delta.values()):
        raise ValueError('both pools and all fixed vote scores required')
    chosen=[]
    for kind,num in [('inter',3),('intra',1)]:
        keys=[k for k,v in configs.items() if v['kind']==kind]
        chosen.extend(sorted(keys,key=lambda k:-mean_delta[k])[:num])  # stable author order ties
    return tuple(chosen)

def lock_full(expanded_vote,geom):
    """Take one W/G pair from independent 325 readouts. No reserve-side selection."""
    if len(expanded_vote)!=4 or set(geom)!=set(LOCAL) or any(
        not isfinite(z) for z in (*expanded_vote.values(),*geom.values())):
        raise ValueError('four shortlisted vote and two fixed geometry scores required')
    return max(expanded_vote,key=expanded_vote.__getitem__),max(LOCAL,key=geom.__getitem__)

def to_slots(weights,groups,delta):
    """Preserve absolute vote total and keep all evidence/branches eligible."""
    ww=tuple(map(float,weights))
    gs=tuple(groups)
    if len(ww)!=len(gs) or set(gs)!=set(delta) or any(w<=0 or not isfinite(w) for w in ww):
        raise ValueError('wrong exact grouped budget')
    orig={g:fsum(w for w,f in zip(ww,gs) if f==g) for g in set(gs)}
    dv=tuple(delta.values())
    if not isclose(fsum(dv),0.,abs_tol=1e-12) or max(map(abs,dv))>.5 or fsum(max(0,x) for x in dv)>1:
        raise ValueError('allocation outside approved simplex dosage')
    if any(orig[g]+delta[g]<=0 for g in orig):raise ValueError('no source removal in this design')
    revised=[w*((orig[g]+delta[g])/orig[g]) for w,g in zip(ww,gs)]
    if not isclose(fsum(revised),fsum(ww),abs_tol=1e-10):
        raise AssertionError('mass drift')
    return revised

def intra_slots(weights,groups,action):
    ww=list(map(float,weights))
    if action is None:return ww
    a=float(action['dose'])
    if abs(a)!=.25:raise ValueError('intra-family charge is pre-fixed .25')
    g0=tuple(groups)
    if action['kind']=='LT-snapshots':
        i,j=LT_SLOTS
        if g0[i]!='LT' or g0[j]!='LT':raise ValueError('LT physical slot differs')
        # positive: earlier anchor transfers to second snapshot, negative is reverse.
        ww[i]-=a;ww[j]+=a
    elif action['kind']=='YOLO-views':
        # Transfers only inside real same-checkpoint view groups; an unpaired parent
        # is not touched. Proportional allocation fixes parent-level ticket totals.
        parents=[fsum(ww[i] for i in pack) for pack in YOLO_PARENTS]
        total=fsum(parents)
        for pack,t in zip(YOLO_PARENTS,parents):
            if any(g0[i]!='YOLO' for i in pack):raise ValueError('TTA physical slot differs')
            h=a*t/total
            anchor,*other=pack
            b=fsum(ww[i] for i in other)
            ww[anchor]-=h
            for i in other:ww[i]+=h*ww[i]/b
    else:raise ValueError('unknown intra-family allocation')
    if any(x<=0 for x in ww):raise ValueError('do not delete a legal view/stream')
    for g in set(g0):
        if not isclose(fsum(x for x,k in zip(ww,g0) if k==g),
                       fsum(x for x,k in zip(weights,g0) if k==g),abs_tol=1e-10):
            raise AssertionError('intra-family changed a family total')
    return ww

@contextmanager
def actual_votes(core,config):
    """Recompute real WBF and existing credit with the new votes; preserve original side scaling."""
    groups=base.family_contract(core)
    saved=core.ww.copy()
    make_pool=core.make_pool
    side_den=sum(saved)
    new=intra_slots(to_slots(saved,groups,config['family']),groups,config['intra'])
    def side(fused,c4,best,unused,best_weight):return make_pool(fused,c4,best,side_den,best_weight)
    try:
        core.ww[:]=new
        core.make_pool=side
        yield
    finally:
        core.ww[:]=saved
        core.make_pool=make_pool

def _peers(members,groups):
    d={}
    for i,x in enumerate(members):
        if x.mass<=0:continue
        g=groups[x.slot]
        d.setdefault(g,[]).append(i)
    reps={g:max(rows,key=lambda i:(members[i].mass,-i)) for g,rows in d.items()}
    return d,reps

def _target(members,groups,mode):
    d,r=_peers(members,groups)
    q=lambda i,j:base._overlap(members[i].corners,members[j].corners)
    if mode=='SHARED-HALF':
        if len(d)<4:return None
        # A family can provide several supporting views but never several peers.
        # Strict common core with one unique outlying physical group.
        valid=[]
        for g,rows in d.items():
            other=[r[h] for h in d if h!=g]
            if not all(q(i,j)>=.90 for i,j in combinations(rows,2)):continue
            other_ok=all(q(i,r[h])>=.90 for h,v in d.items() if h!=g for i in v)
            if not other_ok:continue
            if all(q(i,j)>=.90 for i,j in combinations(other,2)) and all(
                .75<=q(i,j)<.90 for i in rows for j in other):
                valid.append(g)
        return (valid[0],.5) if len(valid)==1 else None
    if mode=='MASS-CAP':
        if len(d)<3:return None
        mass={g:fsum(members[i].mass for i in rows) for g,rows in d.items()}
        g=max(mass,key=lambda h:(mass[h],h)); rest=fsum(x for h,x in mass.items() if h!=g)
        if not mass[g]>rest:return None
        peers=[r[h] for h in d if h!=g]
        if not any(q(i,j)>=.75 for i,j in combinations(peers,2)):return None
        # At most half the original dominant-family coordinate mass per cluster.
        return g,max(.5,rest/mass[g])
    raise ValueError('not a fixed geometry mode')

def geometry(members,groups,mode,key):
    target=_target(members,groups,mode)
    if target is None:return None
    g,factor=target
    old=[m.mass for m in members]
    actual=[w*factor if groups[x.slot]==g else w for x,w in zip(members,old)]
    dose=fsum(old)-fsum(actual)
    if not dose>0:return None
    blinded=old.copy()
    todo=dose
    order=sorted(range(len(members)),key=lambda i:sha256(repr((BLIND_SEED,mode,key,members[i].slot,i)).encode()).digest())
    for i in order:
        taken=min(todo,blinded[i]);blinded[i]-=taken;todo-=taken
        if todo<=1e-15:break
    if not isclose(fsum(actual),fsum(blinded),abs_tol=1e-10,rel_tol=1e-13):
        raise ValueError('blind must remove identical geometry mass')
    return base._centroid(members,actual),base._centroid(members,blinded),g,dose

def loc_path(core,lineage,stem,mode,*,core_groups=None):
    groups=base.MATURE_FAMILY if core_groups is None else tuple(core_groups)
    ref,ranked,kinds,cluster_ids,clusters=lineage
    saved_ids={id(b) for b in ref}
    by_class={}
    for b in ref:by_class.setdefault(b.category,[]).append(b)
    out=list(ranked);blind=list(ranked);stats=Counter();event=[]
    for i,(b,kind,j) in enumerate(zip(ranked,kinds,cluster_ids)):
        if kind!=0 or id(b) not in saved_ids:continue
        m=tuple(base.Member(int(x[3]),float(x[1]),tuple(map(float,x[4:8]))) for x in clusters[j])
        if mode=='SHARED-HALF' and any(id(t)!=id(b) and base._overlap(t.xyxy,b.xyxy)>=.5
                                       for t in by_class[b.category]):continue
        r=geometry(m,groups,mode,(stem,j))
        if r is None:continue
        x,y,group,dose=r
        out[i]=replace(b,xywh=x)
        blind[i]=replace(b,xywh=y)
        stats['eligible']+=1;stats['same_geometry']+=int(x==y);stats['dose']+=dose
        event.append((i,j,group,dose))
        assert all((c.category,c.confidence)==(b.category,b.confidence) for c in (out[i],blind[i]))
    # No reserved seats. Unknown/standalone/bypass untouched. Original NMS90 and Top100.
    submit=lambda items:core.submit(core.nms(items,.9),0)
    return submit(out),submit(blind),dict(stats),event

def discovery(core,pp,stem,expected,allocations):
    """One true REF capture, exact votes per arm, one shared original member trace."""
    groups=base.family_contract(core)
    original=base.capture(core,pp,stem,expected)
    arms={'REF':original[0]}
    for k,delta in allocations.items():
        with actual_votes(core,delta):arms[k]=core.compose(pp,stem,'REF')['REF']
    audit={}
    for k in LOCAL:
        arms[k],arms['BLIND-'+k],a,e=loc_path(core,original,stem,k,core_groups=groups)
        audit[k]=(a,e)
    return arms,audit

def locked_factorial(core,pp,stem,expected,delta,mode):
    """One locked conjunction. Actual weighted membership, never graft original geometry."""
    groups=base.family_contract(core)
    shared=base.capture(core,pp,stem,expected)
    geom,_,sg,eg=loc_path(core,shared,stem,mode,core_groups=groups)
    with actual_votes(core,delta):
        joint_trace=base.capture(core,pp,stem,None,independent_vote=True)
        joint,blind,sj,ej=loc_path(core,joint_trace,stem,mode,core_groups=groups)
    return dict(REF=shared[0],W=joint_trace[0],G=geom,J=joint,J_BLIND=blind),dict(G=(sg,eg),J=(sj,ej))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('prior_aggregate',type=Path)
    a=ap.parse_args()
    x=a.prior_aggregate.read_bytes()
    h=json.loads(x)
    t=plan(h); t['old_aggregate_sha256']=sha256(x).hexdigest()
    t['exact_physical_weight_vectors']={}
    for p in POOLS:
        details=h['result']['original_slots'][p]
        tokens=tuple(details['weights'])
        if tokens!=base.MATURE_NAMES or tuple(details['families'][k] for k in tokens)!=base.MATURE_FAMILY:
            raise ValueError('prior actual physical bank identities do not match')
        weights=tuple(details['weights'][n] for n in tokens)
        if not isclose(sum(weights),float(details['total']),abs_tol=1e-10):
            raise ValueError('old total does not match physical votes')
        t['exact_physical_weight_vectors'][p]=dict(ordered_slot_ids=tokens,old=weights,
          frozen_variants={k:intra_slots(to_slots(weights,base.MATURE_FAMILY,v['family']),
                          base.MATURE_FAMILY,v['intra']) for k,v in t['votes'].items()})
    print(json.dumps(t,indent=2))
if __name__=='__main__':main()
