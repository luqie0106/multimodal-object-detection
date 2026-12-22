"""Resource- and native-receipt-gated N2 continuation under the documented groups."""
from pathlib import Path
import hashlib
import sys
import json
import subprocess as sp
from admission import checked_read, digest, put
from priority import pending_high_priority

GROUPS=(('N2a','OC'),('N2b','TS'))
N2AUTH='Sentinel_17421a51258c8191a5cd776a6cafdb85'
PREFIX='dot-night-1222-n2-mask-'
FLOOR=10*2**30

class NightN2:
 def __init__(self,plan,mod,d,root,native,row,official,start_cpu,publish_profile):
  self.K=plan;self.M=mod;self.D=d;self.ROOT=root;self.native=native;self.row=row
  self.official=official;self.start_cpu=start_cpu;self.publish_profile=publish_profile
 def spec(self,arm):
  name=self.ROOT/'n2'/f'formal-{arm}-fifo-spec.json'
  if not name.exists():return None
  r=self.D/(f'N2{arm}-generated.json')
  if not r.is_file():return None # no enqueue until idempotent exact renderer/manifest recovers
  e=json.loads(r.read_text())
  if e.get('spec_path')!=str(name) or e.get('spec_sha256')!=digest(checked_read(name)):
   raise ValueError('N2 formal spec hash before native add changed')
  data=json.loads(name.read_text())
  if (data.get('id')!=PREFIX+arm.lower() or data.get('authorization')!=N2AUTH or data.get('gpu') is not True
      or data.get('directory')!=str(self.ROOT/'n2'/'formal'/arm) or len(data.get('stages',()))!=2
      or data.get('terminal_receipt')!=str(self.ROOT/'n2'/'formal'/arm/'terminal.json')):
   raise ValueError('wrong isolated N2 native formal spec')
  return data,e
 def guard(self,q,task):
  if q.get('paused') or q.get('release_fence') or pending_high_priority(q,task):
   return 'WAIT_PRODUCTION_OR_NATIVE'
  s=Path('/proc/meminfo').read_text().splitlines()
  mem=int(next(l for l in s if l.startswith('MemAvailable:')).split()[1])
  if mem<7800000:return 'WAIT_REAL_HOST_RAM'
  v=self.ROOT.stat()
  import os
  disk=os.statvfs(self.ROOT)
  if disk.f_bavail*disk.f_frsize<FLOOR+1024**3:return 'WAIT_REAL_HEADROOM'
  return None
 def snapshot(self,q,profile,out):
  if not profile:
   hold=self.guard(q,'dot-night-1222-n2-mask-density-profile-r3')
   return out|{'action':hold or 'ADD_N2_DENSITY_AFTER_N1B'}
  if profile['status'] in ('running','queued'):
   return out|{'action':'WAIT_N2_DENSITY_NATIVE'}
  if profile['status']!='done':
   return out|{'action':'HOLD_N2_DENSITY_NOT_ACCEPTED'}
  snap=self.M.snapshot()
  out['N2_density_evidence']=snap
  if snap.get('status')!='MEASURED':
   return out|{'action':'HOLD_N2_DENSITY_NOT_ACCEPTED'}
  for group,arms in GROUPS:
   rec=self.D/(group+'-group-admission.json')
   prior=json.loads(rec.read_text()) if rec.exists() else None
   if prior and (prior.get('group')!=group or prior.get('profile_terminal_sha256')!=snap.get('profile_terminal_sha256') or prior.get('status')!='GO'):
    raise ValueError('stale/tampered previously admitted N2 group')
   for arm in arms:
    key='N2'+arm
    p=self.spec(arm)
    if not p:
     # N2's only formal decision is a real resource/budget envelope admitted for the whole group.
     hold=self.guard(q,PREFIX+arm.lower())
     if hold:return out|{'action':hold}
     ev=prior or self.M.booked(group) or self.M.evaluate_group(snap,group)
     if ev.get('status')!='GO':
      return out|{'action':ev.get('status','HOLD_N2_GROUP_BUDGET_INVALID'),'N2_group':group,'N2_budget':ev}
     return out|{'action':'PREPARE_N2_ARM','N2_arm':arm,'N2_group':group,'N2_budget':ev}
    spec,e=p
    if not prior:raise ValueError('formal spec exists before whole-group budget decision')
    r=self.row(q,spec)
    if not r:
     hold=self.guard(q,spec['id'])
     if hold:return out|{'action':hold}
     if arm==arms[0]:
      live=self.M.evaluate_group(snap,group)
      if live.get('status')!='GO':
       return out|{'action':live.get('status','WAIT_N2_GROUP_BUDGET'),'N2_group':group,'N2_budget':live}
     return out|{'action':'ADD_N2_ARM','N2_arm':arm,'N2_group':group,'N2_budget':prior}
    if r['status'] in ('queued','running'):
     return out|{'action':'WAIT_N2_FORMAL_NATIVE','N2_arm':arm}
    if r['status']!='done':
     return out|{'action':'HOLD_N2_FORMAL_NATIVE_FAILURE','N2_arm':arm}
    st,g,u,h=self.official(q,key,spec)
    if st=='START_CPU':return out|{'action':'START_N2_CPU','N2_arm':arm,'N2_GPU_sha256':g}
    if st!='CPU_COMPLETE':return out|{'action':st,'N2_arm':arm}
  return out|{'action':'COMPLETE_N1_AND_N2_H600_RESEARCH'}
 def prepare(self,arm,group,ev):
  r=self.D/(group+'-group-admission.json')
  if r.exists():
   if json.loads(r.read_text())!=ev:raise ValueError('previous accepted complete group differs')
  else:
   fresh=self.M.book_group(group)
   if fresh.get('status')!='GO' or fresh.get('profile_terminal_sha256')!=ev.get('profile_terminal_sha256'):
    return 'WAIT_N2_FRESH_WHOLE_GROUP_BUDGET'
   ev=fresh;put(r,ev)
  p=self.M.render_arm(arm,ev)
  e=dict(spec_path=p['spec_path'],spec_sha256=p['spec_sha256'],admission_sha256=digest(checked_read(r)),group=group)
  f=self.D/(f'N2{arm}-generated.json')
  if f.exists() and json.loads(f.read_text())!=e:raise ValueError('N2 generated spec receipt collision')
  if not f.exists():put(f,e)
  return 'PREPARED_NATIVE_SPEC_NO_ENQUEUE'
 def act(self,out):
  a=out['action']
  if a=='ADD_N2_DENSITY_AFTER_N1B':
   return self.publish_profile('PROFILE',out['S_cpu_receipt_sha256'],allow_late_profile=True)
  arm=out['N2_arm']
  if a=='PREPARE_N2_ARM':
   return self.prepare(arm,out['N2_group'],out['N2_budget'])
  s,e=self.spec(arm)
  if a=='START_N2_CPU':
   return self.start_cpu('N2'+arm,out['N2_GPU_sha256'],s)
  if a!='ADD_N2_ARM':raise ValueError('unexpected N2 action')
  mark=self.D/(f'N2{arm}-native-intent.json')
  if mark.exists() and json.loads(mark.read_text())!=e:raise ValueError('N2 native append intent changed')
  if not mark.exists():put(mark,e)
  q=self.native(); old=self.row(q,s)
  if old:
   put(self.D/(f'N2{arm}-native-ack.json'),e|{'status':old['status']})
   return 'ADOPTED_N2_NATIVE'
  stop=self.guard(q,s['id'])
  if stop:return stop
  if digest(checked_read(self.K['q']))!=self.K['native_q_sha256']:
   raise ValueError('verified canonical q changed')
  cp=sp.run([self.K['q'],'add',e['spec_path']],check=False)
  row=self.row(self.native(),s)
  if not row:return 'HOLD_N2_NATIVE_APPEND_'+str(cp.returncode)
  put(self.D/(f'N2{arm}-native-ack.json'),e|{'status':row['status']})
  return 'APPENDED_N2_NATIVE'
