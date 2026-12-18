"""Frozen-association family eligibility and flat-WBF vote perturbations.

This module neither opens datasets nor scores. The explicit mature API receives
existing core, stem, banks, family mapping and a caller-supplied frozen anchor.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
from math import fsum, isclose, isfinite

# Mature H600 only. Slot identity is also checked against the existing core,
# whose banks/checkpoints are hashed. Never apply these positions to production.
MATURE_NAMES = (
    'F1/a1024','F1/b2long_1024','F1/a1152','F1/b1152','F1/b1024_flip',
    'F1/a1024_flip','F1/r0_1024','F1/r1_1280','F1/r1_1280_flip','F1/r1_1536',
    'F1/r1_tiles_2x2','F1/b2long_1280','RT1400-1024','DEIM-Native-Final',
    'RF-native-Final','FullLocal-A','R6','R7','XFinal','C3','Best','C4',
    'R45Final','R45Best','ECDet',
)
MATURE_FAMILY = (*('YOLO',)*12,'RT','DFINE','RF','DEIMv2','DFINE','DEIMv2',
                 'DEIMv2','DEIMv2','DEIMv2','DFINE','LT','LT','IRX')
SUPPORT_IOU = .75  # same value as the original WBF association, no extra fit
RNG_TAG = 'VG-v1:20261218:source-neutral-dose'
ROLE_WITNESS = 'R6/R7-witness-only'
ROLE_SLOTS = frozenset(MATURE_NAMES.index(n) for n in ('R6','R7'))


@dataclass(frozen=True)
class Member:
    slot: int
    mass: float  # original source weight times original native score
    corners: tuple[float,float,float,float]


def family_contract(core):
    if tuple(core.labels)!=MATURE_NAMES:
        raise ValueError('mature route/slot identity differs; exact historical mapping only')
    if len(core.streams)!=len(MATURE_FAMILY):
        raise ValueError('mature source count differs')
    if not any(isclose(sum(core.ww), v,rel_tol=0,abs_tol=1e-10) for v in (38.5,42.5)):
        raise ValueError('mature original route mass differs')
    return MATURE_FAMILY


def redistribute(weights, groups, source, *, dose=.5, omission=False):
    """Flat search only. Conserve full WBF mass/side entrance denominators.

    Omission sets the direct WBF family to zero and is a separate diagnostic.
    It does not remove that family's separately wired C4/Best or R6/R7 role.
    """
    ws=tuple(float(w) for w in weights)
    gs=tuple(groups)
    if len(ws)!=len(gs) or any(not isfinite(w) or w<0 for w in ws):
        raise ValueError('invalid slot budget')
    w=fsum(v for v,g in zip(ws,gs) if g==source)
    v=fsum(v for v,g in zip(ws,gs) if g!=source)
    amount=w if omission else float(dose)
    if not 0<amount<=w or not v>0: raise ValueError('cannot redistribute')
    ans=tuple(z*((w-amount)/w if g==source else (v+amount)/v) for z,g in zip(ws,gs))
    if not isclose(fsum(ans),fsum(ws),rel_tol=0,abs_tol=1e-10):
        raise AssertionError('family redistribution lost mass')
    return ans


def replay_weight(core, pp, stem, group, expected_stock, *, omission=False,
                  already_validated=None):
    groups=family_contract(core)
    ws=core.ww.copy()
    official_fuse, official_pool=core.fuse,core.make_pool
    base_sum=sum(ws)  # exact same floating bypass denominator, not a comparison epsilon
    try:
        old=core.compose(pp,stem,'REF')['REF'] if already_validated is None else already_validated
        if old!=expected_stock: raise ValueError('original exact S0 anchor did not replay')
        core.ww[:]=redistribute(ws,groups,group,omission=omission)
        if omission:
            # Zero direct voters cannot contribute even 0-confidence row counts.
            # Leave `pp[ix[R6/R7]]` untouched for RealCredit, even if their
            # architecture lost its DIRECT geometry/existence route for this arm.
            def omit_fuse(views,iou,weights):
                return official_fuse([b if w>0 else [] for b,w in zip(views,weights)],iou,weights)
            core.fuse=omit_fuse
        def old_side_mass(fused,c4,best,unused_total,best_weight):
            return official_pool(fused,c4,best,base_sum,best_weight)
        core.make_pool=old_side_mass
        out=core.compose(pp,stem,'REF')['REF']
        return old,out
    finally:
        core.ww[:]=ws
        core.fuse,core.make_pool=official_fuse,official_pool


def _overlap(a,b):
    w,h=max(0.,min(a[2],b[2])-max(a[0],b[0])),max(0.,min(a[3],b[3])-max(a[1],b[1]))
    it=w*h; ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-it
    return it/ua if ua>0 else 0.


def _centroid(members,masses):
    den=fsum(masses)
    if not den>0: raise ValueError('no nonzero geometry')
    x,y,X,Y=(fsum(w*m.corners[j] for w,m in zip(masses,members))/den for j in range(4))
    if not (0<=x<X<=1 and 0<=y<Y<=1):
        raise ValueError('illegal weighted original coordinates')
    return ((x+X)/2,(y+Y)/2,X-x,Y-y)


def local_geometry(members,groups,target,reference,*,key,select_slots=None):
    """Return target-removal and neutral equal-mass geometry on one WBF cluster.

    Input reference is the original official WBF Box. The gate is based only on
    source identity, native geometry and original mass; labels never enter.
    """
    by={}
    mass=[m.mass for m in members]
    chosen=lambda m:(m.slot in select_slots) if select_slots is not None else (groups[m.slot]==target)
    own=[i for i,m in enumerate(members) if chosen(m) and m.mass>0]
    if not own: return None
    for i,m in enumerate(members):
        g=groups[m.slot]
        if chosen(m) or m.mass<=0 or _overlap(m.corners,reference)<SUPPORT_IOU:continue
        if g not in by or m.mass>members[by[g]].mass:by[g]=i
    if not any(_overlap(members[i].corners,members[j].corners)>=SUPPORT_IOU
               for i,j in combinations(by.values(),2)):
        return None  # source-exclusive and ambiguous hypotheses stay original
    dose=fsum(mass[i] for i in own)
    new=[w if i not in own else 0. for i,w in enumerate(mass)]
    blind=mass.copy()
    # Fixed hash over label-free source lineage, no fit and no per-frame score scan.
    order=sorted(range(len(members)),key=lambda i:sha256(
        repr((RNG_TAG,key,members[i].slot,i)).encode()).digest())
    left=dose
    for i in order:
        hit=min(blind[i],left)
        blind[i]-=hit
        left-=hit
        if left<=1e-15:break
    if not isclose(fsum(blind),fsum(new),abs_tol=1e-10,rel_tol=1e-13):
        raise AssertionError('control dose differs')
    return _centroid(members,new),_centroid(members,blind),dose,tuple(sorted(by))


def capture(core,pp,stem,expected_stock,*,independent_vote=False):
    """Observe unmodified mature compose. Bind true ranked rows and memberships."""
    official_fuse,official_pool,official_nms=core.fuse,core.make_pool,core.nms
    seen={}
    def fuse(*a,**k):
        z=official_fuse(*a,**k); seen['fused']=z; return z
    def pool(*a,**k):
        z=official_pool(*a,**k); seen['pool']=z; return z
    def nms(rows,t):
        if t==.9:
            if 'ranked' in seen:raise ValueError('non-unique terminal NMS')
            seen['ranked']=rows
        return official_nms(rows,t)
    try:
        core.fuse,core.make_pool,core.nms=fuse,pool,nms
        stock=core.compose(pp,stem,'REF')['REF']
    finally:
        core.fuse,core.make_pool,core.nms=official_fuse,official_pool,official_nms
    if expected_stock is None:
        if not independent_vote:raise ValueError('fixed anchor required')
    elif stock!=expected_stock:raise ValueError('original exact S0 anchor did not replay')
    pool_rows,kinds=seen['pool']; ranked=seen['ranked']
    if len(pool_rows)!=len(kinds) or len(ranked)!=len(kinds):
        raise ValueError('RealCredit-to-terminal shape differs')
    if any((a.category,a.xywh)!=(b.category,b.xywh) for a,b in zip(pool_rows,ranked)):
        raise ValueError('RealCredit-to-terminal identity differs')
    traced,clusters=core.trace(pp,SUPPORT_IOU)
    if traced!=seen['fused'] or len(traced)!=len(clusters):
        raise ValueError('frozen WBF membership trace not stock-exact')
    ids={id(b):j for j,b in enumerate(seen['fused'])}
    for row,kind in zip(pool_rows,kinds):
        if kind==0 and id(row) not in ids:raise ValueError('WBF source row identity lost')
    return stock,ranked,kinds,tuple(ids.get(id(b)) for b in pool_rows),clusters


def replay_geometry(core,pp,stem,target,expected_stock,*,already_captured=None,diagnostic_fixed=False):
    groups=family_contract(core)
    if target not in groups and target!=ROLE_WITNESS:raise ValueError('unknown physical family')
    selection=ROLE_SLOTS if target==ROLE_WITNESS else None
    stock,ranked,kinds,cluster_ids,clusters=(already_captured if already_captured is not None
        else capture(core,pp,stem,expected_stock))
    index={id(b):j for j,b in enumerate(ranked)}
    r0=ranked.copy(); r1=ranked.copy()
    audit=Counter()
    for i,(b,kind,j) in enumerate(zip(ranked,kinds,cluster_ids)):
        if kind!=0:continue  # original native C4/Best side routes are untouched
        m=tuple(Member(int(x[3]),float(x[1]),tuple(map(float,x[4:8]))) for x in clusters[j])
        chosen=[(z.slot in selection if selection is not None else groups[z.slot]==target)
                for z in m]
        if all(chosen):audit['target_only_preserved']+=1
        if not any(chosen):continue
        out=local_geometry(m,groups,target,b.xyxy,key=(stem,j,target),select_slots=selection)
        if out is None:
            audit['target_ambiguous_preserved']+=1
            continue
        main,control,dose,_=out
        if main!=b.xywh:r0[i]=replace(b,xywh=main)
        if control!=b.xywh:r1[i]=replace(b,xywh=control)
        audit['eligible_common']+=1
        audit['main_changes']+=int(main!=b.xywh)
        audit['control_changes']+=int(control!=b.xywh)
        audit['same_replacement']+=int(main==control)
        audit['removed_mass']+=dose
    # No reserved/reintroduced seats. Original terminal NMS on replaced boxes
    # and unchanged old confidence. Fixed-seat variants separate geometry from
    # seat/duplicate transmission; don't run both evaluation endpoints by default.
    terminal=lambda rows:core.submit(core.nms(rows,.9),0)
    fixed=lambda rows:[rows[index[id(b)]] for b in stock]
    arms=dict(REF=stock,G_TARGET=terminal(r0),G_BLIND=terminal(r1))
    if diagnostic_fixed:arms.update(G_TARGET_FIXED=fixed(r0),G_BLIND_FIXED=fixed(r1))
    return arms,dict(audit)


def discovery_frame(core,pp,stem,expected_stock,*,weights=None,geometry=True):
    """One exact mature anchor, then at most seven real weight or two cached geometry arms.

    A future driver uses core.switch first and its identical pool's frozen row
    anchor, then calls this function in canonical stem order. It must separately
    lock outputs and call the original E05 scorer; no GT enters this API.
    """
    groups=family_contract(core)
    if weights is None:weights=tuple(dict.fromkeys(groups))
    cap=capture(core,pp,stem,expected_stock) if geometry else None
    ref=core.compose(pp,stem,'REF')['REF'] if cap is None else cap[0]
    if ref!=expected_stock:raise ValueError('original exact S0 anchor did not replay')
    arms={'REF':ref}
    for g in weights:
        _,arms['W-'+g]=replay_weight(core,pp,stem,g,ref,already_validated=ref)
    audit={}
    if cap is not None:
        a,audit=replay_geometry(core,pp,stem,ROLE_WITNESS,ref,already_captured=cap)
        arms.update(a)
    return arms,audit


def scene_partition(stems,groups,seed='VG-v1:20261218:prelabel-scenes'):
    """Unlabelled split; both pools share exactly the same scene keys.

    Equal-size scene buckets by fixed SHA permutation. These remain repeated
    H600 development data, not externally independent confirmation.
    """
    if set(stems)!=set(groups):raise ValueError('scene mapping missing or extra frame')
    all_groups=sorted(set(groups.values()),key=lambda g:(
        sha256(repr((seed,g)).encode()).digest(),str(g)))
    n=len(all_groups)//2
    disc=set(all_groups[:n])
    return tuple(s for s in stems if groups[s] in disc),tuple(s for s in stems if groups[s] not in disc)
