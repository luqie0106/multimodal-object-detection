"""Actual native worker + actual #176 paused state, only in-memory/small fixtures."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import e7_visual as V

m=V.load_worker(V.WORKER)
p=V.rd(V.Q/'state.json')
assert len(p['tasks'])==176 and p['paused'] and p['tasks'][175]['status']=='done'
original=deepcopy(p)
old=V.rd(V.check(V.BEFORE_CROP,V.OLD_CROP_SHA))
# Deliberately schedule-only synthetic crop row: never execute obsolete source.
crop=V.rd(V.check(V.SYNCHRONOUS_CROP,V.SYNCHRONOUS_CROP_SHA))
edge=V.rd(V.check(V.EDGE,V.EDGE_SHA))
presence=V.rd(V.check(V.KNOWN3,V.KNOWN3_SHA))
with TemporaryDirectory() as w:
 d=Path(w);bars=[];h='8'*64
 for section in (1,2,3):
  s=V.barrier_spec(d/'test-plan.json',h,section)
  s['directory']=str(d/f'bar{section}/fifo');s['terminal_receipt']=str(d/f'bar{section}/hold.json')
  V.arm_barrier(s);bars.append(s)
 closed=deepcopy(p)
 name=V.MEDOID_REPAIR;hold=V.MEDOID_HOLD
 fake_d=d/'independent-production-hold.json'
 V.atomic(fake_d,dict(outcome='COMPLETE',role='CONTROL_ONLY_MANUAL_PAUSE',for_subject=name))
 closed[V.KEY] if V.KEY in closed else None
 closed['owner_e7_finish_approved_batch_v1']=[dict(role='MEDOID',subject=name,barrier=hold)]
 closed['tasks'] += [
   dict(spec={'id':name,'directory':str(d/'ma')},status='failed',logical_slot=168,attempt_ordinal=5,release_proof={'safe':True}),
   dict(spec={'id':hold,'directory':str(d/'mb')},status='done',logical_slot=168,attempt_ordinal=6,release_proof={'safe':True},
        formal_terminal={'kind':'fresh','path':str(fake_d),'sha256':V.sha(fake_d)})]
 for source,expected in ((p,5),(closed,7)):
  assert V.confirmed_r16_false_monitor_fence(source,source['tasks'][168])
  n=V.derive(source,m,old,[crop,edge,presence],bars,h)
  assert n['tasks'][172]['attempt_ordinal']==expected and n['paused'] and m.eligible(n) is None
  for test,bar in zip((crop,edge,presence),bars):
   n.update(paused=False,pause_policy={'manual':False,'system':None})
   a,_=m.eligible(n); assert a['spec']==test;a['status']='done'
   z,_=m.eligible(n);assert z['spec']==bar
   m.stage_finished(n,z,{'safe':True},0,last=True,value={'outcome':'COMPLETE'},pause_requested=True)
   assert n['paused'] and m.eligible(n) is None
  assert n['tasks'][168]==source['tasks'][168]
  assert [x['spec']['id'] for x in m.logical_rows(n) if x['status']=='queued']==[V.KEEP[170],V.KEEP[175]]
 fake=deepcopy(closed);fake['tasks'][177]['release_proof']['safe']=False
 try:V.derive(fake,m,old,[crop,edge,presence],bars,h)
 except ValueError:pass
 else:raise AssertionError('unsafe optional Medoid release accepted')
 fake=deepcopy(p);fake['e7_r16_monitor_release_reconciliation_v1']['proof_sha256']='0'*64
 try:V.derive(fake,m,old,[crop,edge,presence],bars,h)
 except ValueError:pass
 else:raise AssertionError('foreign R16 release exception accepted')
assert p==original
print('PASS actual 176-row #176 hold + optional safe 178-row Medoid fixture; valid three-stage order; false lease proofs rejected; no queue writes')
