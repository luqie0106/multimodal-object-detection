"""N1 H -> official CPU -> S durable relay using only the canonical native q.
The sole local event observer is independent of any SSH/client; no timer or GPU owner.
"""
import sys,os,json,time,subprocess as sp,datetime,fcntl,importlib.util
from pathlib import Path
plan_path=Path(sys.argv[1]); plan_sha=sys.argv[2]
sys.path.insert(0,str(plan_path.parent/'lib'))
from admission import pin,checked_read,digest,put
from priority import pending_high_priority
from receipts import gpu_complete,official_n1_n2_arm
from event_bridge import follow
from budget import nomination
from n2_night_chain import NightN2
K=pin(plan_path,plan_sha)
for a in K['sources'].values():
 if digest(checked_read(a['path']))!=a['sha256']:raise ValueError('source changed '+a['path'])
AUTH='Sentinel_deae65d2b3848191971398b647eb610e'
assert K['authority']==AUTH
Q=Path(K['native_state']);NATIVE=Path(K['q']);ROOT=Path(K['night_root']);WD=Path(K['project']);D=Path(K.get('durable_state',str(plan_path.parent/'state')))
SCORE=Path(K['score']); base=ROOT/'n1-freeanchor'; statef=D/'status.json'
assert not Q.is_symlink() and D.is_dir() and K['mode']=='live-local'
PHASES=('H','S')
CPU_UNIT={x:f'mmd-night-n1-{x.lower()}-h600-cpu-1222.service' for x in PHASES}
CPU_UNIT.update({f'N2{x}':f'mmd-night-n2-{x.lower()}-h600-cpu-1222.service' for x in 'OCTS'})
SPEC={x:pin(a['path'],a['sha256']) for x,a in K['specs'].items()}

def native():return json.loads(checked_read(Q))
def read(p):return json.loads(checked_read(p))
def row(q,s):
 rr=[r for r in q['tasks'] if r['spec']['id']==s['id'] or r['spec']['directory']==s['directory']]
 if not rr:return None
 if len(rr)!=1 or rr[0]['spec']!=s:raise ValueError('canonical native ID/spec conflict')
 return rr[0]
def unit_props(name):
 p=sp.run(['/usr/bin/systemctl','--user','show',name,'-p','LoadState','-p','ActiveState','-p','SubState','-p','Result','-p','MainPID','-p','ExecMainStatus','-p','ExecMainCode','-p','InvocationID'],text=True,check=False,capture_output=True)
 return dict(l.split('=',1) for l in p.stdout.splitlines() if '=' in l)
def running(u):return u.get('ActiveState') in ('active','activating','reloading','deactivating') and int(u.get('MainPID',0))>0
def arm_info(key):
 if key.startswith('N2'):return key[-1], 'n2', ROOT/'n2'/'formal'/key[-1]/'score'
 return key, 'n1-freeanchor', base/'formal'/key/'score'
def scoring_child_live(key,unit):
 p=D/(key+'-score-child.json')
 if not p.is_file() or not running(unit):return False
 z=read(p);child=z.get('child_pid')
 if type(child) is not int or z.get('systemd_invocation')!=unit.get('InvocationID') or z.get('wrapper_pid')!=int(unit['MainPID']):return False
 try:
  argv=Path(f'/proc/{child}/cmdline').read_bytes().split(b'\0')
 except OSError:
  return False
 return str(SCORE).encode() in argv and z.get('scorer_sha256')==K['score_sha256']
def exit_proven(u,proof):
 if not (proof.get('exit_code')==0 and proof.get('systemd_invocation') and proof.get('completion_policy')=='actual_subprocess_zero_then_verified_arrays'):
  return False
 if u.get('LoadState')=='not-found':
  # The worker proof is already durable from a previous actual invocation. Never use defaults from show.
  return True
 return (u.get('LoadState')=='loaded' and u.get('ActiveState')=='active' and u.get('SubState')=='exited'
         and u.get('InvocationID')==proof['systemd_invocation'] and u.get('Result')=='success'
         and u.get('ExecMainCode')=='1' and u.get('ExecMainStatus')=='0' and u.get('MainPID')=='0')
def formal_gpu(q,key,spec):
 arm,family,_=arm_info(key); g,data=gpu_complete(q,spec['id'],spec)
 if data.get('arm')!=arm or data.get('images')!=600:raise ValueError('wrong native endpoint')
 if family=='n2':
  if (data.get('outcome')!='N2_FORMAL_COMPLETE' or data.get('native_task_id')!=spec['id'] or data.get('steps')!=7000
      or data.get('absolute')!=10500 or data.get('fp32') is not True or data.get('batch')!=2 or data.get('labels_read') is not False):
   raise ValueError('wrong N2 scientific native dose/scope')
 elif data.get('updates')!=8400:raise ValueError('wrong fixed N1 endpoint')
 return g
def official(q,key,spec=None):
 spec=spec or SPEC[key];arm,family,d=arm_info(key); p=d/'complete.json';g=formal_gpu(q,key,spec);u=unit_props(CPU_UNIT[key])
 if running(u):return 'CPU_ACTIVE',g,u,None
 if p.is_file():
  ep=D/(key+'-score-exit.json')
  if not ep.is_file():return 'HOLD_CPU_NO_DURABLE_EXIT',g,u,None
  e=read(ep)
  h,_=official_n1_n2_arm(q,arm,family,spec,p,None,g)
  if (e.get('gpu_terminal_sha256')!=g or e.get('official_score_sha256')!=h or e.get('task_id')!=spec['id']
      or e.get('key')!=key or e.get('scorer_sha256')!=K['score_sha256'] or not exit_proven(u,e)):
   return 'HOLD_CPU_WRONG_EXIT_PROOF',g,u,None
  return 'CPU_COMPLETE',g,u,h
 if u.get('ActiveState')=='failed':return 'HOLD_CPU_FAILURE',g,u,None
 if u.get('LoadState')=='loaded' and u.get('ActiveState')=='active':
  return 'HOLD_CPU_UNEXPECTED_LOADED_UNIT',g,u,None
 return 'START_CPU',g,u,None
def start_cpu(key,term,spec=None):
 spec=spec or SPEC[key];p=D/(key+'-score-intent.json')
 o=dict(key=key,native_sha256=term,name=CPU_UNIT[key],authority=AUTH,spec=spec)
 if p.exists():
  if any(read(p).get(k)!=v for k,v in o.items()):raise ValueError('local score intent collision')
 else:put(p,o|{'started_intent_epoch':time.time()})
 if running(unit_props(CPU_UNIT[key])): return 'ADOPT_ACTIVE_CPU'
 if digest(checked_read(SCORE))!=K['score_sha256']:raise ValueError('official scorer changed before use')
 cmd=['/usr/bin/systemd-run','--user','--quiet','--remain-after-exit','--unit='+CPU_UNIT[key],
      '--property=RuntimeMaxSec=infinity','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1',
      '--setenv=OPENBLAS_NUM_THREADS=1','--working-directory='+str(WD),'/usr/bin/taskset','-c','6','/usr/bin/ionice','-c3',
      '/usr/bin/nice','-n19',sys.executable,'-Bu',str(Path(__file__).resolve()),str(plan_path.resolve()),plan_sha,'score-worker',key]
 sp.run(cmd,check=True)
 return 'SUBMITTED_CPU_ONLY'
def score_worker(key):
 iv=os.environ.get('INVOCATION_ID')
 if not iv or len(iv)!=32:raise ValueError('not a real systemd CPU worker invocation')
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.sched_getaffinity(0)!={6} or os.nice(0)<19:
  raise ValueError('wrong official CPU isolation')
 intent=read(D/(key+'-score-intent.json')); spec=intent['spec'];g=formal_gpu(native(),key,spec)
 if g!=intent.get('native_sha256') or intent.get('authority')!=AUTH or intent.get('name')!=CPU_UNIT[key]:
  raise ValueError('score worker invocation lacks exact durable authority')
 arm,family,d=arm_info(key);p=d/'complete.json'
 if p.exists():raise ValueError('do not repeat an already sealed scorer')
 if digest(checked_read(SCORE))!=K['score_sha256']:raise ValueError('official scorer source drift')
 proc=sp.Popen([sys.executable,'-Bu',str(SCORE),family,arm,spec['id'],g])
 put(D/(key+'-score-child.json'),dict(key=key,systemd_invocation=iv,wrapper_pid=os.getpid(),
         child_pid=proc.pid,scorer_sha256=K['score_sha256'],gpu_terminal_sha256=g))
 code=proc.wait()
 if code:
  raise RuntimeError('official scorer child exited '+str(code))
 h,_=official_n1_n2_arm(native(),arm,family,spec,p,None,g)
 put(D/(key+'-score-exit.json'),dict(key=key,task_id=spec['id'],gpu_terminal_sha256=g,official_score_sha256=h,
            exit_code=0,scorer_sha256=K['score_sha256'],systemd_invocation=iv,
            completion_policy='actual_subprocess_zero_then_verified_arrays'))
def publish_native(key,condition,allow_late_profile=False):
 spec=SPEC[key]; p=D/(key+'-native-intent.json')
 evid={'authority':AUTH,'task_id':spec['id'],'spec_path':K['specs'][key]['path'],'spec_sha256':K['specs'][key]['sha256'],'bound_condition':(K['profile_smoke_terminal_sha256'] if key=='PROFILE' else condition)}
 if p.exists() and read(p)!=evid:raise ValueError('native intent conflict')
 if not p.exists():put(p,evid)
 q=native(); existing=row(q,spec)
 if existing:
  put(D/(key+'-native-ack.json'),evid|{'native_status':existing['status']})
  return 'ADOPT_EXISTING_NATIVE'
 if q.get('paused') or q.get('release_fence') or pending_high_priority(q,spec['id']):return 'WAIT_OTHER_NATIVE_OR_PRODUCTION'
 if digest(checked_read(NATIVE))!=K['native_q_sha256'] or digest(checked_read(evid['spec_path']))!=evid['spec_sha256']:
  raise ValueError('native q or exact authorized spec changed')
 if key=='PROFILE':
  if not allow_late_profile and (not scoring_child_live('H',unit_props(CPU_UNIT['H'])) or (base/'formal'/'H'/'score'/'complete.json').exists()):
   return 'WAIT_PROFILE_H_CPU_WINDOW_CLOSED'
  if allow_late_profile and official(q,'S')[0]!='CPU_COMPLETE':
   return 'WAIT_PROFILE_N1B_NOT_COMPLETE'
  if digest(checked_read(K['profile_permit_path']))!=K['profile_permit_sha256']:
   raise ValueError('profile permit changed')
  put(D/'PROFILE-event-evidence.json',dict(route='AFTER_N1B' if allow_late_profile else 'EARLY_H_CPU',
                    route_trigger_sha256=condition,immutable_smoke_sha256=evid['bound_condition']))
 cp=sp.run([str(NATIVE),'add',evid['spec_path']],check=False)
 q=native();r=row(q,spec)
 if not r:return 'HOLD_NATIVE_APPEND_FAILED_'+str(cp.returncode)
 put(D/(key+'-native-ack.json'),evid|{'native_status':r['status']})
 return 'APPENDED_NATIVE'

def snapshot(q):
 h=row(q,SPEC['H']); s=row(q,SPEC['S']); profile=row(q,SPEC['PROFILE'])
 out=dict(authority=AUTH,plan_sha256=plan_sha,H=h['status'] if h else 'MISSING',S=s['status'] if s else 'NOT_ENROLLED',
          N2_density=profile['status'] if profile else 'NOT_ENROLLED',N2_formal='HOLD_ACTUAL_DENSITY_AND_COMPLETE_GROUP_BUDGET')
 if not h or h['status'] not in ('queued','running','done'):
  return out|{'action':'HOLD_H_NATIVE_NOT_VERIFIED'}
 if h['status']!='done':
  return out|{'action':'WAIT_H_NATIVE_TERMINAL'}
 # Upstream monitoring uses the sealed arm immediately, without depending on the session.
 hst,hg,hu,hs=official(q,'H')
 out|={'H_cpu':hst,'H_native_sha256':hg,'H_cpu_receipt_sha256':hs}
 if hst=='START_CPU':return out|{'action':'START_H_CPU'}
 if hst=='CPU_ACTIVE':
  p=D/'H-score-intent.json'
  if not profile and p.exists() and scoring_child_live('H',hu) and time.time()-read(p).get('started_intent_epoch',0)<90 and not s and not (base/'formal'/'H'/'score'/'complete.json').exists() and not q.get('paused') and not q.get('release_fence') and not pending_high_priority(q,SPEC['PROFILE']['id']):
   # The 90s is only a nomination window relative to the CPU stage, never a time limit on work.
   m=int(next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')).split()[1])
   if m>=7800000:return out|{'action':'ADD_N2_DENSITY_IN_H_CPU_GAP'}
  return out|{'action':'WAIT_H_CPU'}
 if hst!='CPU_COMPLETE':return out|{'action':hst}
 if not s:
  if q.get('paused') or q.get('release_fence') or pending_high_priority(q,SPEC['S']['id']):
   return out|{'action':'WAIT_S_HIGHER_PRIORITY_OR_NATIVE_FENCE'}
  return out|{'action':'ADD_S_NATIVE'}
 if s['status'] in ('queued','running'):return out|{'action':'WAIT_S_NATIVE_TERMINAL'}
 if s['status']!='done':return out|{'action':'HOLD_S_NATIVE_NOT_VERIFIED'}
 ss,sg,su,sr=official(q,'S')
 out|={'S_cpu':ss,'S_native_sha256':sg,'S_cpu_receipt_sha256':sr}
 if profile and profile['status']=='done':
  h,r=gpu_complete(q,SPEC['PROFILE']['id'],SPEC['PROFILE'])
  out|={'N2_density_actual_sha256':h,'N2_density_outcome':r['outcome']}
 if ss=='START_CPU':return out|{'action':'START_S_CPU'}
 if ss=='CPU_COMPLETE':
  return N2.snapshot(q,profile,out)
 return out|{'action':ss if ss.startswith('HOLD') else 'WAIT_S_CPU'}

def reconcile(why,dry=False):
 try:z=snapshot(native())
 except (OSError,ValueError,KeyError,TypeError,RuntimeError,sp.SubprocessError) as e:
  if dry:raise
  z=dict(action='HOLD_UNVERIFIABLE_LOCAL_EVIDENCE',detail=str(e),authority=AUTH,plan_sha256=plan_sha)
 if dry:
  print(json.dumps(z,sort_keys=True));return
 put(statef,z)
 a=z['action']
 try:
  if a=='START_H_CPU':z['local_result']=start_cpu('H',z['H_native_sha256'])
  elif a=='START_S_CPU':z['local_result']=start_cpu('S',z['S_native_sha256'])
  elif a=='ADD_N2_DENSITY_IN_H_CPU_GAP':z['local_result']=publish_native('PROFILE',z['H_native_sha256'])
  elif a=='ADD_S_NATIVE':z['local_result']=publish_native('S',z['H_cpu_receipt_sha256'])
  elif a in ('ADD_N2_DENSITY_AFTER_N1B','PREPARE_N2_ARM','ADD_N2_ARM','START_N2_CPU'):
   z['local_result']=N2.act(z)
 except (OSError,ValueError,KeyError,TypeError,RuntimeError,sp.SubprocessError) as e:
  z['local_result']='HOLD_EXTERNAL_HANDOFF:'+str(e)
 put(statef,z)
 print(json.dumps(z,sort_keys=True),flush=True)

_m=K['sources']['n2_group_admission']
_module_spec=importlib.util.spec_from_file_location('mmd_n2_measured_group_exact',_m['path'])
_mod=importlib.util.module_from_spec(_module_spec)
_module_spec.loader.exec_module(_mod)
N2=NightN2(K,_mod,D,ROOT,native,row,official,start_cpu,publish_native)
if sys.argv[3]=='dry':reconcile('dry',True)
elif sys.argv[3]=='score-worker':score_worker(sys.argv[4])
elif sys.argv[3]=='follow':
 with (D/'relay.lock').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  follow(reconcile,None,units=tuple(CPU_UNIT.values())+('mmd-local-health.service',))
else:raise SystemExit('unknown mode')
