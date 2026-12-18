"""Small scene-free structural fixture, no AP and no real assets."""
from dataclasses import dataclass, replace
from math import fsum, sqrt, isclose
from prototype import (MATURE_NAMES as names,MATURE_FAMILY as groups,ROLE_WITNESS,
   ROLE_SLOTS, Member, _centroid, capture, discovery_frame, local_geometry,
   redistribute, replay_geometry, replay_weight, scene_partition)


@dataclass(frozen=True)
class Box:
    category:int
    xywh:tuple
    confidence:float
    @property
    def xyxy(self):
        x,y,w,h=self.xywh
        return x-w/2,y-h/2,x+w/2,y+h/2


def M(slot,w,x):return Member(slot,w,(x,.10,x+.3,.40))
C=(M(16,.45,.10),M(17,.35,.105),M(12,.60,.128),M(14,.55,.129))
U=(M(16,.20,.54),)
AMB=(M(17,.60,.22),M(0,.20,.24),M(1,.20,.25))
initial=[3.5/12]*12+[2.,2.,4.,4.,.5,.5,4.,4.,4.,4.,2.,2.,2.]


class Core:
    labels=names
    def __init__(self):
        self.ww=initial.copy()
        self.streams=[(k,{},w) for k,w in zip(names,self.ww)]
        self.bank=[Box(0,_centroid(C,[m.mass for m in C]),.31),
                   Box(0,_centroid(U,[m.mass for m in U]),.21),
                   Box(1,_centroid(AMB,[m.mass for m in AMB]),.22)]
        self.native=Box(6,(.8,.8,.1,.1),.20)
        self.last_fuse_views=None
        self.last_witness=None
        self.last_side_denominator=None
    def trace(self,views,t):
        assert t==.75
        z=[[0,m.mass,1,m.slot,*m.corners] for m in C]
        u=[[0,m.mass,1,m.slot,*m.corners] for m in U]
        a=[[1,m.mass,1,m.slot,*m.corners] for m in AMB]
        return list(self.bank),[z,u,a]
    def fuse(self,views,iou,weights):
        assert iou==.75
        self.last_fuse_views=views
        return list(self.bank)
    def make_pool(self,bank,c4,best,total,bw):
        self.last_side_denominator=total
        return [*bank,self.native],[0,0,0,1]
    def nms(self,rows,threshold):
        assert threshold==.9
        return rows
    def submit(self,rows,k):
        assert k==0
        return sorted(rows,key=lambda x:-x.confidence)[:100]
    def compose(self,pp,stem,mode):
        assert mode=='REF'
        a=self.fuse(pp,.75,self.ww.copy())
        b,_=self.make_pool(a,[],[],sum(self.ww),4)
        self.last_witness=pp[16],pp[17]
        credited=[replace(z,confidence=sqrt(z.confidence*.68)) for z in b]
        return {'REF':self.submit(self.nms(credited,.9),0)}


groups0=tuple(dict.fromkeys(groups))
for g in groups0:
    weights=redistribute(initial,groups,g)
    assert isclose(fsum(weights),fsum(initial),abs_tol=1e-12)
    assert isclose(fsum(w0-w for w0,w,a in zip(initial,weights,groups) if a==g),.5)
    removed=redistribute(initial,groups,g,omission=True)
    assert not any(x for x,a in zip(removed,groups) if a==g)
    assert isclose(fsum(removed),fsum(initial),abs_tol=1e-12)
print('PASS equal absolute direct-family dose and total mass, including hard omission')

core=Core()
pp=[[i] for i in range(len(names))]
stock=core.compose(pp,'fixture','REF')['REF']
before=tuple(core.ww); den=sum(before)
fixed=capture(core,pp,'fixture',stock)
o,n=replay_geometry(core,pp,'fixture',ROLE_WITNESS,stock,already_captured=fixed,diagnostic_fixed=True)
assert n['eligible_common']==1 and n['target_only_preserved']==1
assert n['target_ambiguous_preserved']==2  # includes target-only and one distinct group
assert isclose(n['removed_mass'],.8)
assert o['G_TARGET_FIXED'][0].xywh!=stock[0].xywh
assert [b.confidence for b in o['G_TARGET_FIXED']]==[b.confidence for b in stock]
assert o['G_TARGET_FIXED'][1:]==stock[1:]
assert o['G_TARGET']==o['G_TARGET_FIXED']
assert not local_geometry(U,groups,ROLE_WITNESS,stock[1].xyxy,key=('miss',),select_slots=ROLE_SLOTS)
print('PASS role-only coordinates, same old credit/order, true mixed-cluster gate, preserved exclusive/ambiguous/native side candidates')

_,end=replay_weight(core,pp,'fixture','DFINE',stock,omission=True)
assert core.last_fuse_views[16]==[] and core.last_fuse_views[21]==[]
assert core.last_witness==(pp[16],pp[17])
assert core.last_side_denominator==den and tuple(core.ww)==before
arm,audit=discovery_frame(core,pp,'fixture',stock)
assert len(arm)==10 and arm['REF']==stock and audit['eligible_common']==1
assert tuple(core.ww)==before
print('PASS existing compose seam, side denominator/witness retention, one-anchor ten-arm execution API')

try:
    bad=[replace(stock[0],confidence=.0),*stock[1:]]
    discovery_frame(core,pp,'fixture',bad)
except ValueError as e:
    assert 'exact S0' in str(e)
else:
    raise AssertionError('old anchor mismatch worked')
old=core.trace
core.trace=lambda p,t: ([replace(core.bank[0],confidence=.05),*core.bank[1:]],old(p,t)[1])
try:
    discovery_frame(core,pp,'fixture',stock)
except ValueError as e:
    assert 'trace not stock-exact' in str(e)
else:
    raise AssertionError('old trace mismatch worked')
print('PASS fail-closed historical REF and cached lineage parity')

g={'a':1,'b':1,'c':2,'d':3,'e':4,'f':4,'g':5,'h':6}
x,y=scene_partition(tuple(g),g)
assert set(x)|set(y)==set(g) and not set(x)&set(y)
assert not {g[s] for s in x}&{g[s] for s in y}
print('PASS deterministic whole-scene split with no count or label selection')
