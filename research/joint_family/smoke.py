"""Pure structural synthetic test. No candidate archive, labels or AP."""
from dataclasses import dataclass,replace
from math import fsum,isclose,sqrt
from pathlib import Path
import json
import joint as j

@dataclass(frozen=True)
class Box:
    category:int
    xywh:tuple
    confidence:float
    @property
    def xyxy(self):
        x,y,w,h=self.xywh
        return x-w/2,y-h/2,x+w/2,y+h/2

class Core:
    labels=j.base.MATURE_NAMES
    def __init__(self):
        self.ww=[3.5/12]*12+[2.,2.,4.,4.,.5,.5,4.,4.,4.,4.,2.,2.,2.]
        self.streams=list(zip(self.labels,self.ww))
        self.trace_votes=[]; self.credits=[]; self.totals=[]
        self.side=Box(1,(.72,.68,.2,.18),.30)
        self.exclusive=Box(2,(.46,.48,.1,.12),.15)
    def _layout(self):
        native=[(12,.08,.100),(13,.08,.101),(14,.08,.102),(18,.70,.132)]
        ms=[j.base.Member(i,p*self.ww[i],(x,.1,x+.3,.4)) for i,p,x in native]
        box=Box(0,j.base._centroid(ms,[m.mass for m in ms]),.60+.001*fsum(self.ww[i] for i,w,x in native))
        return [box,self.exclusive],[[[0,m.mass,1,m.slot,*m.corners] for m in ms],
                           [[2,1.,1.,16,*self.exclusive.xyxy]]]
    def fuse(self,pp,iou,w):
        assert iou==.75
        return self._layout()[0]
    def trace(self,pp,t):
        self.trace_votes.append(tuple(self.ww))
        return self._layout()
    def make_pool(self,f,c4,best,total,bw):
        self.totals.append(total)
        return [*f,self.side],[0,0,1]
    def nms(self,rows,t):
        assert t==.90
        return rows
    def submit(self,rows,k):return sorted(rows,key=lambda b:-b.confidence)[:100]
    def compose(self,pp,s,k):
        assert k=='REF'
        a=self.fuse(pp,.75,self.ww)
        b,_=self.make_pool(a,[],[],sum(self.ww),4.)
        self.credits.append((tuple(self.ww),pp[16],pp[17],[(v.category,v.xywh) for v in b]))
        return {'REF':self.submit(self.nms([replace(x,confidence=sqrt(x.confidence*(.68+.05*x.xywh[0]))) for x in b],.9),0)}

b=json.loads(Path('design.json').read_text())
a=j.plan(json.loads(Path('../vote_geometry/result-aggregate.json').read_text()))
assert b['votes']==a['votes'] and b['basis_rank']==6 and len(b['votes'])==22
v=b['votes']; core=Core(); initial=tuple(core.ww)
doses=lambda x:fsum(y for y in v[x]['family'].values() if y>0)
assert [doses(k) for k in ['D1+-low','D1+','D1+-high']]==[.25,.50,1.]
for g in j.FAMILIES:
 assert any(x['family'][g]>0 for x in v.values()) and any(x['family'][g]<0 for x in v.values())
for x,p in v.items():
 w=j.intra_slots(j.to_slots(initial,j.base.MATURE_FAMILY,p['family']),j.base.MATURE_FAMILY,p['intra'])
 assert all(z>0 for z in w) and isclose(fsum(w),fsum(initial),abs_tol=1e-12)
 if x.startswith('YOLO'):
  for alias in j.YOLO_PARENTS:assert isclose(fsum(w[i] for i in alias),fsum(initial[i] for i in alias),abs_tol=1e-12)
 if x.startswith('LT'):
  assert isclose(fsum(w[i] for i in j.LT_SLOTS),fsum(initial[i] for i in j.LT_SLOTS),abs_tol=1e-12)
adv=j.promote_pilot(v,{x:i/100 for i,x in enumerate(v)})
assert len(adv)==4 and [v[x]['kind'] for x in adv]==['inter']*3+['intra']
assert j.lock_full({x:i for i,x in enumerate(adv)},dict(zip(j.LOCAL,[0,1])))==(adv[-1],'MASS-CAP')
print('PASS 22 frozen configurations, six equality axes, receiver signs and three matched doses')
print('PASS both physical intra-family paths preserve per-family/parent budgets and deterministic advance 3+1')

pp=[[i] for i in range(len(core.labels))]
stock=core.compose(pp,'illustration','REF')['REF']
disc,audit=j.discovery(core,pp,'illustration',stock,v)
assert len(disc)==27 and all(audit[x][0]['eligible']==1 for x in j.LOCAL)
assert tuple(core.ww)==initial
assert len(core.credits)==24 and len(core.trace_votes)==1
fact,au=j.locked_factorial(core,pp,'illustration',stock,v['D1+'],'SHARED-HALF')
assert len(fact)==5 and core.trace_votes[-2]!=core.trace_votes[-1]
assert core.trace_votes[-2]==initial
assert core.credits[-1][0]==core.trace_votes[-1] and core.credits[-1][1:3]==(pp[16],pp[17])
assert core.credits[-1][3]!=core.credits[-2][3]
assert all(isclose(q,sum(initial),abs_tol=0) for q in core.totals)
assert fact['REF']==stock and fact['W']==disc['D1+']
assert all(fact['W'][i].confidence==fact['J'][i].confidence==fact['J_BLIND'][i].confidence for i in range(3))
assert fact['J'][0].xywh!=fact['W'][0].xywh and fact['J'][1:]==fact['W'][1:]
assert fact['G'][0].confidence==fact['REF'][0].confidence
assert au['G'][0]['eligible']==1 and au['J'][0]['eligible']==1
assert tuple(core.ww)==initial
print('PASS strict geometry and mass cap, both label-free, source-alone/native tickets preserved')
print('PASS joint blind shares active W votes/head/trace, actual geometry changes only downstream')
try:j.discovery(core,pp,'illustration',[replace(stock[0],confidence=0.),*stock[1:]],v)
except ValueError as e:assert 'exact S0' in str(e)
else:raise AssertionError('did not reject broken old anchor')
print('PASS exact old REF fail closed')
