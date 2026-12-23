"""N3 paired fit/export, real Fusion CPU or R5 only; scientific mechanics in rp9_core."""
import argparse, gzip, hashlib, importlib.util, json, os, random, re, shutil, signal, subprocess, sys, time, uuid
from pathlib import Path
import numpy as np
import torch
import rp9_core as C

PY=C.H/'miniconda3/envs/fusion/bin/python';ROOT=C.R;D=C.D
RNG_VERSION=1
STOP=False
AUTH='Sentinel_f7544aad2c0c8191aed145035d4a9ce9'
QUEUE=ROOT/'runs/ops/training-queue'
PRIORITY_SHA='e2f82c0a38046218abc52d907fbe903f09ddba457338485d59a518bdf558400b'
def path(mode,phase):return D/mode/phase
def rd(p):return json.loads(Path(p).read_bytes())
def enc(obj):return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def blob(b):return hashlib.sha256(b).hexdigest()
def source():
 return {'runner':C.sha(Path(__file__)),'core':C.sha(Path(C.__file__)),'contract':C.CONTRACT,'legacy':C.LEGACY,'donor':C.DONOR,'adapt':C.ADAPT,'training_manifest':C.TRAIN}
def syncdir(p):
 fd=os.open(p,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def publish(p,obj,replace=False,binary=False):
 b=obj if binary else enc(obj)
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and not replace:
  assert p.read_bytes()==b,p
  return blob(b)
 q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.pending')
 with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 if replace:os.replace(q,p)
 else:os.link(q,p);q.unlink()
 syncdir(p.parent)
 return blob(b)
def append(p,obj):
 with p.open('ab') as f:f.write(enc(obj));f.flush()
def denied(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  p=os.fsdecode(args[0]).replace('\\','/').lower()
  if 'test1000' in p:raise PermissionError('out of scope')
sys.addaudithook(denied)
def pause(*_):
 global STOP
 STOP=True
def resource(dev,initial=False):
 assert Path(sys.executable)==PY and Path.cwd()==ROOT
 if shutil.disk_usage(D).free < (10<<30)+(256<<20):raise RuntimeError('research SSD reserve 10 GiB')
 if STOP or (os.environ.get('MMD_PAUSE_FILE') and Path(os.environ['MMD_PAUSE_FILE']).is_file()):
  print('R5 pause; latest committed generation and native shards retained',flush=True);raise SystemExit(75)
 if dev=='cpu':assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 else:
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
  assert os.environ.get('MMD_QUEUE_RUN_TOKEN') and os.environ.get('INVOCATION_ID') and 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text()
  if initial:
   fd=os.fstat(int(os.environ['MMD_GPU_LOCK_FD']));p=(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').stat()
   assert (fd.st_dev,fd.st_ino)==(p.st_dev,p.st_ino)
   assert torch.cuda.is_available() and torch.cuda.device_count()==1
   torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
   torch.cuda.set_per_process_memory_fraction(float(min(1.0,C.CAP/torch.cuda.get_device_properties(0).total_memory)),0)
def seed():
 torch.set_num_threads(1);random.seed(46);np.random.seed(46);torch.manual_seed(46)
def rng(dev):
 return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if dev=='cuda' else []}
def restore_rng(s,dev):
 random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])
 if dev=='cuda':torch.cuda.set_rng_state_all(s['cuda'])
def step_fields():
 ids,flips=C.schedule()
 return ids,flips,blob(enc([ids,flips]))
def independent_model(phase,dev,cls):
 m=C.Pair(phase,dev,cls)
 params={g:dict(z.items()) for g,z in m.groups.items()}
 assert all(p.dtype==torch.float32 and p.requires_grad for g in params.values() for p in g.values())
 assert len({id(p) for g in params.values() for p in g.values()})==sum(len(g) for g in params.values())
 ema={key:{n:t.detach().clone() for n,t in v.items()} for key,v in params.items()}
 opt={k:torch.optim.SGD(list(g.values()),lr=C.lr(1),momentum=.9,weight_decay=.0001,nesterov=False) for k,g in params.items()}
 assert all(not o.state for o in opt.values())
 return m,params,ema,opt
def load_state(file,mode,phase):
 q=torch.load(file,map_location='cpu',weights_only=False)
 assert q['source']==source() and q['mode']==mode and q['phase']==phase
 i=q['step'];ids,f,dig=step_fields()
 assert 1<=i<=C.STEPS and q['schedule']==dig and q['order']==ids and q['flips']==f and q['cursor']==2*i
 assert q['next_flips']==f[2*i:2*i+2] and len(q['next_stems'])==(2 if i<C.STEPS else 0)
 assert q['last_lr']==C.lr(i) and q['next_lr']==(C.lr(i+1) if i<C.STEPS else None)
 assert set(q['rng'])=={'python','numpy','torch','cuda'} and q['rng']['torch'].dtype==torch.uint8
 assert len(q['rng']['cuda'])==(0 if mode=='cpu' else 1)
 g=('cls','O') if phase=='a' else ('T','S')
 assert tuple(q['online'])==tuple(q['ema'])==tuple(q['optimizer'])==g
 for k in g:
  m,e,o=q['online'][k],q['ema'][k],q['optimizer'][k]
  assert len(m)==(12 if k=='cls' else 3) and list(m)==list(e) and len(o['param_groups'])==1
  par=o['param_groups'][0];ids=par['params'];states=o['state'];assert len(ids)==len(m)==len(states)
  assert par['lr']==C.lr(i) and par['momentum']==.9 and par['weight_decay']==.0001 and not par['nesterov']
  for name,tag in zip(m,ids):
   x,y,mom=m[name],e[name],states[tag]['momentum_buffer']
   assert x.dtype==y.dtype==mom.dtype==torch.float32 and x.shape==y.shape==mom.shape
   assert all(torch.isfinite(t).all().item() for t in (x,y,mom))
 return q
def proof(q,file):
 return {'outcome':'INDEPENDENT_VERIFIED','source':q['source'],'checkpoint_sha256':C.sha(file),'bytes':file.stat().st_size,
         'phase':q['phase'],'mode':q['mode'],'step':q['step'],'cursor':q['cursor'],'next_stems':q['next_stems'],'next_flips':q['next_flips'],
         'classification_reference':q['classification_reference'],'refine_seed':q['refine_seed'],'online':{k:C.tensors_hash(v) for k,v in q['online'].items()},
         'ema':{k:C.tensors_hash(v) for k,v in q['ema'].items()},'states':{k:len(v['state']) for k,v in q['optimizer'].items()},
         'rng_names':sorted(q['rng'])}
def pointer(train,ck,pf,task,stage,prefix):
 if task is None:return
 token=os.environ['MMD_QUEUE_RUN_TOKEN'];assert len(token)==32 and all(v in 'abcdef0123456789' for v in token)
 assert ck.parent==train and ck.stat().st_nlink==1 and ck.stat().st_size==pf['bytes'] and pf['checkpoint']==ck.name
 publish(train/(prefix+'-rolling.json'),{'outcome':'CHECKPOINT_COMMITTED','task_id':task,'stage':stage,'run_token':token,
         'checkpoint':ck.name,'step':pf['step'],'checkpoint_bytes':pf['bytes'],'checkpoint_sha256':pf['checkpoint_sha256']},replace=True)
def checkpoint(a,phase,mode,step,m,params,ema,o,ds,order,flips,dh,c_ref,task,stage):
 train=a/'train';train.mkdir(exist_ok=True);dev='cpu' if mode=='cpu' else 'cuda'
 name=f'step-{step:05d}-'+uuid.uuid4().hex[:12];q=train/(name+'.pending');ck=train/(name+'.pt')
 state={'source':source(),'mode':mode,'phase':phase,'step':step,'cursor':2*step,'order':order,'flips':flips,'schedule':dh,
        'last_lr':C.lr(step),'next_lr':C.lr(step+1) if step<C.STEPS else None,'rng':rng(dev),
        'next_stems':[ds[i][0] for i in order[2*step:2*step+2]],'next_flips':flips[2*step:2*step+2],
        'refine_seed':m.refine_seed,'initial_class_seed':m.initial_class,'classification_reference':c_ref,
        'online':{k:{n:t.detach() for n,t in z.items()} for k,z in params.items()},'ema':ema,
        'optimizer':{k:z.state_dict() for k,z in o.items()}}
 with q.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
 argv=[str(PY),'-Bu',str(Path(__file__).resolve()),'verify','--mode',mode,'--phase',phase,'--checkpoint',str(q)]
 z=json.loads(subprocess.check_output(argv,env=env,text=True).splitlines()[-1])
 assert z['checkpoint_sha256']==C.sha(q) and z['step']==step and z['source']==source()
 os.link(q,ck);q.unlink();syncdir(train)
 z['checkpoint']=ck.name;publish(ck.with_suffix('.json'),z)
 pointer(train,ck,z,task,stage,'fit')
 return ck,z
def accepted(train,ck,mode,phase):
 assert ck.parent==train and ck.resolve()==ck and ck.suffix=='.pt' and ck.stat().st_nlink==1 and ck.name.startswith('step-')
 z=rd(ck.with_suffix('.json'))
 assert z['outcome']=='INDEPENDENT_VERIFIED' and z['source']==source() and z['mode']==mode and z['phase']==phase
 assert ck.stat().st_size==z['bytes'] and C.sha(ck)==z['checkpoint_sha256'] and ck.name==z['checkpoint']
 return ck,z
def committed(a,mode,phase,task,stage='fit'):
 train=a/'train';p=train/(stage+'-rolling.json');s=rd(p)
 assert p.resolve()==p and p.stat().st_nlink==1 and s['outcome']=='CHECKPOINT_COMMITTED' and s['task_id']==task
 assert s['stage']==phase.upper()+'-'+stage
 ck,z=accepted(train,train/s['checkpoint'],mode,phase)
 assert s['checkpoint_sha256']==z['checkpoint_sha256'] and s['checkpoint_bytes']==z['bytes'] and s['step']==z['step']
 return ck,z
def broker(a,mode,phase):
 names=('MMD_QUEUE_RESTART_CHECKPOINT','MMD_QUEUE_RESTART_CHECKPOINT_SHA256','MMD_QUEUE_RESTART_STEP')
 v=[os.environ.get(n) for n in names]
 if not any(v):return None
 assert all(v);ck,z=accepted(a/'train',Path(v[0]),mode,phase)
 assert z['checkpoint_sha256']==v[1] and z['step']==int(v[2])
 return ck,z
def verified_pilot(a,mode,phase):
 train=a/'train'
 for q in sorted(train.glob('step-*.json'),reverse=True):
  ck=train/rd(q)['checkpoint'];return accepted(train,ck,mode,phase)
 raise FileNotFoundError(train)
def actual_attempt(a,phase,mode='formal'):
    top=path(mode,phase)
    assert a.parent==top and a.resolve()==a and re.fullmatch(r'attempt-r[0-9]{2}',a.name),a
    return a

def before_first_update(args,a):
    target=args.priority_file
    assert target and target.resolve()==target and target.is_relative_to(D/'automation')
    C.pin(target,PRIORITY_SHA)
    sys.path.insert(0,str(target.parent))
    spec=importlib.util.spec_from_file_location('n3_r5_priority_exact',target)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    token=os.environ['MMD_QUEUE_RUN_TOKEN']
    status=a/'first-update-boundary.json'
    proof=module.check_initial(QUEUE,args.task_id,token,
        [a/'train/fit-rolling.json',a/'first-update-committed.json',a/'steps.jsonl'],status)
    assert proof['run_token']==token and proof['task_id']==args.task_id and proof['prior_successful_updates']==0
    if proof['decision']=='DEFER':
        publish(args.terminal,{'outcome':'ENGINEERING_STOP','reason':'N3_ZERO_UPDATE_PRIORITY_DEFER',
            'group_id':'dot-night-1222-n3-reppoints-'+args.phase,'task_id':args.task_id,'native_task_id':args.task_id,
            'phase':args.phase,'run_token':token,'actual_successful_updates':0,'no_native_export':True,
            'priority_decision_sha256':C.sha(status)})
        raise SystemExit(76)
    assert proof['decision']=='START'

def exact_365_prestart_repair(args,a,receipt,previous_id):
    # One specifically authorized pre-CUDA engineer failure. This is not
    # priority DEFER, a general retry, or reuse of any attempted checkpoint.
    cold='dot-night-1222-n3-rp9-cuda-admit-a'
    assert (args.mode,args.phase,a.name,previous_id,args.task_id)==(
        'smoke','a','attempt-r01',cold,cold+'-r01')
    assert not {'previous_native_terminal_sha256','previous_first_boundary_sha256'} & set(receipt)
    old=path('smoke','a')/'attempt-r00'; auto=D/'automation'
    evidence=auto/'n3a-prestart-repair.json'
    def exact_file(p,h):
        assert p.resolve()==p and p.is_file() and p.stat().st_nlink==1,p
        return C.pin(p,h)
    proof=rd(exact_file(evidence,receipt['previous_prestart_repair_sha256']))
    expected={
        'schema':'N3_R5_EXACT_365_PRESTART_REPAIR_V1',
        'previous_dispatch_id':cold,'native_position':365,'native_exit_code':1,'native_stage':'A-pilot1',
        'native_row_sha256':'2fd25f9e4a7ed91cf9ff757db7acf7f1f14894aecd92302f6a7a8a94cd1501e0',
        'old_spec_sha256':'716d340265050280e01cca6bebf19370c18d131d3cb89ab32a824e5f950609cb',
        'old_permit_sha256':'1d19c6501572d5f57af431c6970a0cb9797d1287bf06daebbe7a1bd16a4d1808',
        'stderr_sha256':'5715a29f6661b800cbe8d5184f4947802e3bbbc5fba85c12f10adcfcbbccf64a',
        'result_sha256':'58a1dd77772843d308b6bcf85c4574d3425b965c70d80cda8cf151f0f2664f01',
        'successful_updates':0,'no_native_export':True,
        'reason':'V5_SMOKE_AUTHORIZATION_SERIALIZATION_MISMATCH',
        'repair_authorization':'Sentinel_dd176ebedc3c819198b1089d0cdd7ae0'}
    assert proof==expected
    old_spec=rd(exact_file(auto/'specs'/(cold+'.json'),proof['old_spec_sha256']))
    old_permit=rd(exact_file(auto/'smoke-permits'/(cold+'.json'),proof['old_permit_sha256']))
    assert old_permit['task_id']==cold and old_permit['prepared_spec_sha256']==proof['old_spec_sha256']
    assert old_permit['authorization']==old_spec['authorization']==AUTH+': N3a approved, N3b conditional; no running time cutoff'
    rows=rd(QUEUE/'state.json')['tasks']
    assert len(rows)>=365 and [i for i,z in enumerate(rows,1) if z['spec']['id']==cold]==[365]
    row=rows[364]
    canonical=json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    assert blob(canonical)==proof['native_row_sha256'] and row['spec']==old_spec
    assert row['status']=='failed' and row['task_outcome']=='ENGINEERING_FAILURE' and row['failed_stage']=='A-pilot1'
    assert row['stage']==0 and row['exit_code']==1 and row['pid'] is None
    assert row['formal_terminal']=={'kind':'missing','path':str(old/'admission.json')}
    release=row['release_proof']; lk=release['kernel_gpu_lock']; lock=(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock').stat()
    assert release['safe'] is True and lk['safe'] is True and lk['kernel_reacquired_after_prior_handle_closed'] is True
    assert lk['inode']==[lock.st_dev,lock.st_ino] and not release['gpu']['compute_apps']
    train=old/'train'; result=train/'A-pilot1.result.json'; stderr=train/'A-pilot1.stderr.log'; stdout=train/'A-pilot1.stdout.log'
    attempt=train/f"A-pilot1.attempt-{row['attempt_start_ns']}.json"
    # An allowlist of the four original R5 artifacts independently excludes
    # boundary writes, work/log shards, any candidate exports and any checkpoint.
    assert old.resolve()==old and set(old.iterdir())=={train} and train.resolve()==train
    assert set(train.iterdir())=={result,attempt,stderr,stdout}
    z=rd(exact_file(result,proof['result_sha256']))
    assert exact_file(attempt,proof['result_sha256']).read_bytes()==result.read_bytes()
    assert z['stage']=='A-pilot1' and z['exit_code']==1 and z['checkpoint'] is None
    assert z['run_token']==row['run_token'] and z['argv']==old_spec['stages'][0]['argv']
    assert z['stderr_path']==str(stderr) and z['stdout_path']==str(stdout)
    assert exact_file(stdout,'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855').stat().st_size==0
    err=exact_file(stderr,proof['stderr_sha256']).read_text()
    assert "assert (j['schema'],j['status'])==schema and j['authorization']==AUTH" in err and err.rstrip().endswith('AssertionError')

def attempt_admission(args,a):
    phase=args.phase;mode=args.mode
    group='dot-night-1222-n3-reppoints-'+phase
    base=group if mode=='formal' else 'dot-night-1222-n3-rp9-cuda-admit-'+phase
    ix=int(a.name[-2:]); expected=base if ix==0 else base+f'-r{ix:02d}'
    assert args.task_id==expected
    lane='admissions' if mode=='formal' else 'smoke-permits'
    p=D/'automation'/lane/(expected+'.json');j=rd(p)
    schema=('N3_R5_GROUP_ADMISSION_V1','ADMITTED_R5') if mode=='formal' else ('N3_R5_SMOKE_ADMISSION_V1','ADMITTED_SMOKE')
    assert (j['schema'],j['status'])==schema and j['authorization']==AUTH
    assert j['phase']==phase and j['group_id']==group and j['task_id']==expected and j['attempt_index']==ix
    spec=Path(j['prepared_spec_path'])
    assert spec.resolve()==spec and spec.is_relative_to(D/'automation') and C.sha(spec)==j['prepared_spec_sha256']
    qs=rd(spec)
    assert qs['id']==expected and qs['gpu'] is True and qs['directory']==str(a/'train') and qs['terminal_receipt']==str(args.terminal)
    stages=('fit','export') if mode=='formal' else ('pilot1','pilot2')
    assert [v['name'] for v in qs['stages']]==[phase.upper()+'-'+x for x in stages]
    if mode=='formal':
        scratch=path('smoke',phase);ad=rd(scratch/'admission.json')
        assert ad['outcome']=='COMPLETE' and ad['mode']=='smoke' and ad['phase']==phase and ad['effective_updates']==32 and ad['fresh_process_restored_step1']
        scratch_attempt=actual_attempt(scratch/ad['attempt_dir'],phase,'smoke')
        assert rd(scratch_attempt/'admission.json')==ad and ad['native_task_id'] in qs['after']
    if mode=='smoke':
        proof=path('cpu',phase)/'admission.json'
        z=rd(proof)
        assert C.sha(proof)==j['cpu_admission_sha256'] and z['mode']=='cpu' and z['outcome']=='COMPLETE' and z['effective_updates']==2
    if 'previous_prestart_repair_sha256' in j:
        exact_365_prestart_repair(args,a,j,j['previous_dispatch_id'])
    elif ix:
        previous_id=base if ix==1 else base+f'-r{ix-1:02d}'
        assert j['previous_dispatch_id']==previous_id
        prev=path(mode,phase)/f'attempt-r{ix-1:02d}'
        z=rd(C.pin(prev/args.terminal.name,j['previous_native_terminal_sha256']))
        q=rd(C.pin(prev/'first-update-boundary.json',j['previous_first_boundary_sha256']))
        assert z['outcome']=='ENGINEERING_STOP' and z['reason']=='N3_ZERO_UPDATE_PRIORITY_DEFER' and z['actual_successful_updates']==0 and z['no_native_export']
        assert q['decision']=='DEFER' and q['prior_successful_updates']==0 and z['task_id']==q['task_id']==previous_id
        assert z['run_token']==q['run_token'] and z['priority_decision_sha256']==j['previous_first_boundary_sha256']
        assert not (prev/'train/fit-rolling.json').exists() and not (prev/'first-update-committed.json').exists() and not (prev/'steps.jsonl').exists()
    return j

def check_science_receipt(receipt,actual_terminal_sha):
    # Machine admission and exact dependency hashes are checked separately; a digest of a HOLD or STOP is not consent.
    assert receipt.get('schema')=='N3A_E05_PROVENANCE_GATE_V1'
    assert receipt.get('decision')=='ALLOW_CONDITIONALLY' and receipt.get('allow_conditionally') is True
    assert type(receipt.get('unknown')) is int and receipt['unknown']==0
    assert receipt.get('decision_not_authorization') is True
    assert receipt.get('dependencies',{}).get('training_terminal')==actual_terminal_sha

def reference_class(mode,phase,args,admission=None):
 if phase=='a':return None,{'kind':'old_A700','artifact_sha256':C.ADAPT}
 a=path('cpu' if mode=='cpu' else 'formal','a')
 if mode=='cpu':
  p,meta=verified_pilot(a,'cpu','a');assert meta['step']==2;outside='cpu'
 else:
  finished=rd(a/'train-complete.json')
  origin=actual_attempt(a/finished['attempt_dir'],'a')
  p,meta=committed(origin,'formal','a',finished['native_task_id'])
  assert rd(origin/'train-complete.json')==finished
  assert meta['step']==C.STEPS and finished['checkpoint_sha256']==meta['checkpoint_sha256'];outside='formal'
  terminal=rd(a/'gpu-terminal.json')
  assert terminal['outcome']=='COMPLETE' and terminal['native_task_id']==finished['native_task_id'] and terminal['checkpoint_sha256']==meta['checkpoint_sha256']
  decision=admission
  assert decision['formal_c_final_sha256']==meta['checkpoint_sha256']
  assert decision['formal_a_terminal_sha256']==C.sha(a/'gpu-terminal.json')
  science=rd(C.pin(D/'analysis/n3a-decision.json',decision['scientific_receipt_sha256']))
  check_science_receipt(science,decision['formal_a_terminal_sha256'])
 q=load_state(p,outside,'a')
 return q['ema']['cls'],{'kind':'CPU_probe_C_step2' if mode=='cpu' else 'formal_C_final_EMA',
                         'artifact_sha256':meta['checkpoint_sha256'],'classification_sha256':meta['ema']['cls']}
def restore(ck,z,params,ema,o,ds,mode,phase,m,c_ref,a,dev):
 q=load_state(ck,mode,phase);j=q['step']
 assert q['classification_reference']==c_ref and q['refine_seed']==m.refine_seed and q['initial_class_seed']==m.initial_class
 with torch.no_grad():
  for k,group in params.items():
   for n,t in group.items():t.copy_(q['online'][k][n]);ema[k][n].copy_(q['ema'][k][n])
 for k,g in params.items():
  o[k].load_state_dict(q['optimizer'][k]);assert C.tensors_hash(g)==z['online'][k]
 restore_rng(q['rng'],dev)
 assert q['next_stems']==[ds[i][0] for i in q['order'][2*j:2*j+2]] and q['next_flips']==q['flips'][2*j:2*j+2]
 append(a/'restores.jsonl',{'step':j,'cursor':2*j,'next_stems':q['next_stems'],'next_flips':q['next_flips'],'pid':os.getpid(),'sha256':z['checkpoint_sha256']})
 return j
def batch_update(m,params,ema,opt,recs,f,j,inspect,gate=None):
 t=time.monotonic();u=j+1
 for o in opt.values():o.zero_grad(set_to_none=True)
 z,stats=C.objectives(m,recs,f)
 if inspect:
  # Losses share only detached pixels/features. Real autograd confirms no cross-branch route.
  for group,loss in z.items():
   others=[x for k,v in params.items() if k!=group for x in v.values()]
   gs=torch.autograd.grad(loss,others,allow_unused=True,retain_graph=True)
   assert all(x is None for x in gs)
   stats['independent_loss_cross_grad']=False
  before={k:[v.detach().clone() for v in p.values()] for k,p in params.items()}
 for k,loss in z.items():loss.backward()
 norms={}
 for k,p in params.items():
  assert all(v.grad is not None for v in p.values())
  n=torch.nn.utils.clip_grad_norm_(list(p.values()),35,error_if_nonfinite=True);norms[k]=float(n)
  # A completely empty pair legally yields differentiable zero localization, not a bad update.
  if k=='cls' or any(v['assigned_positive'] for v in stats['image_supervision']):assert norms[k]>0
 if gate is not None:gate()
 for k,p in params.items():
  opt[k].param_groups[0]['lr']=C.lr(u);opt[k].step()
  with torch.no_grad():torch._foreach_lerp_(list(ema[k].values()),list(p.values()),.01)
 if inspect:
  with torch.no_grad():
   stats['effective_delta_max']={k:max(float((t-o).abs().max()) for t,o in zip(p.values(),before[k])) for k,p in params.items()}
   if any(v['assigned_positive'] for v in stats['image_supervision']):assert all(v>0 for v in stats['effective_delta_max'].values())
 if m.dev.type=='cuda':
  torch.cuda.synchronize();stats['reserved']=torch.cuda.max_memory_reserved();stats['allocated']=torch.cuda.max_memory_allocated();assert stats['reserved']<=C.CAP
 return {'step':u,'seconds':time.monotonic()-t,'lr_used':C.lr(u),'fp32':True,'losses':{k:float(v.detach()) for k,v in z.items()},
         'grad_norm':norms,'clipped':{k:v>35 for k,v in norms.items()},'stems':[q[0] for q in recs],'flips':list(f),**stats}


def publish_native(a,model,pf,phase,mode,limit,args):
 # Training labels are never opened by the export verb; this calls only a pinned image manifest.
 out={k:D/mode/k/'export' for k in model.arm_names};hashes={k:{} for k in out}; totals={k:0 for k in out}
 for q in out.values():q.mkdir(parents=True,exist_ok=True)
 hw= model.dev.type
 cls=C.tensors_hash(model.m.learn)
 for r in C.manifest_h600()[:limit]:
  resource(hw)
  s,p,w,h,dig=r;w=int(w);h=int(h);files={k:v/(s+'.json.gz') for k,v in out.items()}
  z={}
  for k,f in files.items():
   if f.exists():
    m=json.loads(gzip.decompress(f.read_bytes()))
    assert m['stem']==s and m['input_sha']==dig and m['size']==[w,h] and m['checkpoint_sha']==pf['checkpoint_sha256'] and m['classifier_sha256']==cls and m['arm']==k
    z[k]=m
  if set(z)!=set(out):
   x,_,shape=model.old.sample((s,C.pin(Path(p),dig),w,h,[]))
   z0=C.native(model,x.to(model.dev),shape)
   for k,n in z0.items():
    o={'stem':s,'size':[w,h],'arm':k,'input_sha':dig,'checkpoint_sha':pf['checkpoint_sha256'],'classifier_sha256':cls,**n}
    if k in z:assert z[k]==o,'native resumed pair disagrees in same input'
    else:publish(files[k],gzip.compress(enc(o),compresslevel=1,mtime=0),binary=True)
    z[k]=o
  arms=list(z)
  def positions(m):
   return [(u['level'],u['cell_y'],u['cell_x'],u['class'],u['score'],u['initial_xyxy']) for u in m['before_native']]
  assert positions(z[arms[0]])==positions(z[arms[1]]),'same classifier and initial point schedule required'
  for k,o in z.items():
   assert len(o['rows'])==len(o['provenance'])<=100
   assert all(t['native_index']==i for i,t in enumerate(o['provenance']))
   hashes[k][s]=C.sha(files[k]);totals[k]+=len(o['rows'])
  if len(hashes[arms[0]])%100==0:print('native',phase,len(hashes[arms[0]]),flush=True)
 ex={}
 for k,p in out.items():
  ex[k]=publish(p/'export-complete.json',{'outcome':'COMPLETE','phase':phase,'arm':k,'mode':mode,'step':pf['step'],'images':limit,
      'checkpoint_sha256':pf['checkpoint_sha256'],'classifier_sha256':cls,'labels_read':False,'native':C.NATIVE_SPEC,
      'rows':totals[k],'shard_sha256':hashes[k],'image_manifest_sha256':C.H600})
 summary={'outcome':'COMPLETE','native_task_id':args.task_id,'phase':phase,'images':limit,'checkpoint_sha256':pf['checkpoint_sha256'],
          'classifier_sha256':cls,'export_sha256':ex,'same_classifier_and_initial_native_positions':True,'source':source(),
          'total_new_successful_updates':pf['step'],'peak_native_reserved':torch.cuda.max_memory_reserved() if hw=='cuda' else 0}
 if mode=='formal':
  summary['r5_run_token']=os.environ['MMD_QUEUE_RUN_TOKEN']
  summary['logical_group_id']='dot-night-1222-n3-reppoints-'+phase
  summary['attempt_dir']=a.name
  terminal=args.terminal; canonical=path('formal',phase)/'gpu-terminal.json'
  for out in (terminal,canonical):
   if out.exists():
    previous=rd(out)
    for k in ('images','phase','native_task_id','checkpoint_sha256','classifier_sha256','export_sha256','source'):assert summary[k]==previous[k]
    publish(a/'terminal-history'/(C.sha(out)+'.json'),previous)
   publish(out,summary,replace=out.exists())
 else:
  publish(a/'native-admission.json',summary)
 return summary
def set_ema(model,q):
 assert model.refine_seed==q['refine_seed'] and model.initial_class==q['initial_class_seed']
 for k,g in model.groups.items():g.load_state_dict(q['ema'][k],strict=True)
def stem_checks(model,records,count):
 # Substantive preflight: original C and new C agree on the exact old NMS path at the common source.
 if model.phase!='a' or count!=1:return
 r=records[0];x,_,s=model.old.sample(r,False);x=x.to(model.dev)
 with torch.inference_mode():
  original=model.old.export(model.m,x,s)
  ours=C.native(model,x,s)['C']['rows']
 other=[[q['cls'],q['score'],*q['xyxy']] for q in original]
 assert other==ours,'shared forward must reconstruct original model and original NMS at the same inputs'
 return len(ours)
def run():
 p=argparse.ArgumentParser();p.add_argument('action',choices=('verify','pilot1','pilot2','fit','fit-resume','export','export-resume'))
 p.add_argument('--mode',required=True,choices=('cpu','smoke','formal'));p.add_argument('--phase',required=True,choices=('a','b'))
 p.add_argument('--checkpoint',type=Path);p.add_argument('--task-id');p.add_argument('--stage')
 p.add_argument('--directory',type=Path);p.add_argument('--terminal',type=Path);p.add_argument('--priority-file',type=Path)
 args=p.parse_args();mode=args.mode;phase=args.phase;act=args.action;task=args.task_id;resume=act.endswith('-resume');verb=act.removesuffix('-resume')
 assert Path(sys.executable)==PY and Path.cwd()==ROOT
 if act=='verify':
  assert args.checkpoint and os.environ.get('CUDA_VISIBLE_DEVICES')==''
  torch.set_num_threads(1);z=load_state(args.checkpoint,mode,phase);print(json.dumps(proof(z,args.checkpoint),allow_nan=False),flush=True);return
 assert args.checkpoint is None
 if mode=='formal':
  ident='dot-night-1222-n3-reppoints-'+phase
  assert re.fullmatch(re.escape(ident)+r'(?:-r[0-9]{2})?',task or '') and args.stage==phase.upper()+'-'+verb and verb in ('fit','export')
  assert args.directory and args.terminal
  a=actual_attempt(args.directory,phase)
  assert args.terminal==a/'gpu-terminal.json' and args.terminal.resolve()==args.terminal
  if verb=='fit' and not resume:assert not (path(mode,phase)/'train-complete.json').exists(),'a completed group must never refit'
  permit=attempt_admission(args,a)
 elif mode=='smoke':
  ident='dot-night-1222-n3-rp9-cuda-admit-'+phase
  assert re.fullmatch(re.escape(ident)+r'(?:-r[0-9]{2})?',task or '') and verb in ('pilot1','pilot2') and args.stage==phase.upper()+'-'+verb
  assert args.directory and args.terminal
  a=actual_attempt(args.directory,phase,'smoke')
  assert args.terminal==a/'admission.json' and args.terminal.resolve()==args.terminal
  permit=attempt_admission(args,a)
  if verb=='pilot1':assert not (path(mode,phase)/'admission.json').exists(),'completed smoke must not repeat'
 else:
  assert not args.directory and not args.terminal and not args.priority_file and verb in ('pilot1','pilot2')
  permit=None;a=path(mode,phase)
 a.mkdir(parents=True,exist_ok=True)
 dev='cpu' if mode=='cpu' else 'cuda'
 resource(dev,True);seed();signal.signal(signal.SIGTERM,pause);signal.signal(signal.SIGINT,pause)
 cls,c_ref=reference_class(mode,phase,args,permit);m,params,ema,o=independent_model(phase,dev,cls)
 train=a/'train';train.mkdir(exist_ok=True); last=None
 if verb=='export':
  p_b=broker(a,mode,phase);assert not p_b or resume
  ck,last=p_b or committed(a,mode,phase,task)
  done=rd(a/'train-complete.json');assert done['checkpoint_sha256']==last['checkpoint_sha256'] and last['step']==C.STEPS and done['classification_reference']==c_ref
  pointer(train,ck,last,task,args.stage,'export')
  q=load_state(ck,mode,phase);set_ema(m,q)
  publish_native(a,m,last,phase,mode,600,args)
  return
 order,flips,dh=step_fields();ds=C.manifest_train(m.old);start=0
 if verb=='fit':
  bb=broker(a,mode,phase)
  if resume:
   ck,last=bb or committed(a,mode,phase,task)
   start=restore(ck,last,params,ema,o,ds,mode,phase,m,c_ref,a,dev)
  else:assert not bb and not (train/'fit-rolling.json').exists() and not any(train.glob('step-*.json')),'cannot re-run accepted formal state'
 elif act=='pilot2':
  ck,last=verified_pilot(a,mode,phase);start=restore(ck,last,params,ema,o,ds,mode,phase,m,c_ref,a,dev)
 elif (a/'first.json').is_file():
  p,z=verified_pilot(a,mode,phase);assert z['step']>=1
  return
 end=C.STEPS if verb=='fit' else 1 if act=='pilot1' else 2 if mode=='cpu' else 32
 assert 0<=start<=end and (act!='pilot2' or start in (1,end))
 if verb=='fit' and (a/'train-complete.json').is_file():
  finished=rd(a/'train-complete.json')
  assert last and last['step']==end and finished['checkpoint_sha256']==last['checkpoint_sha256']
  publish(path('formal',phase)/'train-complete.json',finished);return
 if act=='pilot2' and (a/'admission.json').is_file():
  final=rd(a/'admission.json')
  assert last and last['step']==end and final['checkpoint_sha256']==last['checkpoint_sha256']
  if mode=='smoke':publish(path(mode,phase)/'admission.json',final)
  return
 batches=[]
 if mode=='cpu' and act=='pilot1' and phase=='a':
  parity=stem_checks(m,[ds[order[0]]],1)
  publish(a/'legacy-native-parity.json',{'source':source(),'single_image_exact':True,'rows':parity,'blind_h600_untouched':True})
 for j in range(start,end):
  resource(dev)
  sl=slice(2*j,2*j+2);records=[ds[t] for t in order[sl]]
  hook=(lambda:before_first_update(args,a)) if mode in ('formal','smoke') and j==0 else None
  try:q=batch_update(m,params,ema,o,records,flips[sl],j,j<2 or j==31 or (j+1)%700==0,hook)
  except RuntimeError as e:
   append(a/'failure.jsonl',{'generation_step':last['step'] if last else None,'failed_step':j+1,'cause':str(e),'pid':os.getpid()})
   raise
  q['pid']=os.getpid();append(a/'steps.jsonl',q);batches.append(q)
  if j==0 or (verb=='fit' and (j+1==32 or (j+1)%700==0)) or j+1==end:
   ck,last=checkpoint(a,phase,mode,j+1,m,params,ema,o,ds,order,flips,dh,c_ref,task if mode=='formal' else None,args.stage)
   if mode in ('formal','smoke') and j==0:publish(a/'first-update-committed.json',{'step':1,'task_id':task,'checkpoint_sha256':last['checkpoint_sha256'],'priority_decision_sha256':C.sha(a/'first-update-boundary.json')})
  if j+1==32 and verb=='fit':
   publish(a/f'first32-{os.getpid()}.json',{'step':32,'checkpoint_sha256':last['checkpoint_sha256'],'independent_readback':True,
    'max_reserved':max(t.get('reserved',0) for t in batches),'metrics_from_completed_updates':[v['seconds'] for v in batches if v['step']>=6]})
  if j<2 or (j+1)%100==0 or j+1==end:print(json.dumps({k:v for k,v in q.items() if k!='stems'}),flush=True)
 assert last and last['step']==end
 if act=='pilot1':
  publish(a/'first.json',{'phase':phase,'mode':mode,'effective_updates':1,'checkpoint_sha256':last['checkpoint_sha256'],
    'classification_reference':c_ref,'refine_seed':m.refine_seed,'groups':{k:sum(t.numel() for t in v.values()) for k,v in params.items()},
    'metrics':batches[-1]})
 elif act=='pilot2':
  q=load_state(ck,mode,phase);set_ema(m,q);n=publish_native(a,m,last,phase,mode,1,args)
  proof_a=rd(a/'first.json');steps={z['step']:z for z in map(json.loads,(a/'steps.jsonl').read_text().splitlines())}
  assert set(range(1,end+1))<=set(steps) and steps[2]['stems']==[ds[i][0] for i in order[2:4]] and steps[2]['flips']==flips[2:4]
  if phase=='b':
   aa=steps[1];assert sum(x['changed_axis_positive'] for x in aa['image_supervision'])>0 and abs(aa['grad_norm']['T']-aa['grad_norm']['S'])>1e-9
  secs=[q['seconds'] for j,q in sorted(steps.items()) if min(6,end)<=j<=end]
  finished={'outcome':'COMPLETE','mode':mode,'phase':phase,'effective_updates':end,'checkpoint_sha256':last['checkpoint_sha256'],
    'fresh_process_restored_step1':proof_a['checkpoint_sha256']!=last['checkpoint_sha256'] and bool((a/'restores.jsonl').read_text()),
    'median_steady_seconds':float(np.median(secs)),'p90_steady_seconds':float(np.quantile(secs,.9)),
    'max_reserved_bytes':max(q.get('reserved',0) for q in steps.values()),'largest_native_batch_canvas':max(sum(int(y)*int(x) for y,x in q['canvas']) for q in steps.values()),
    'native_group_sha256':C.sha(a/'native-admission.json'),'classification_reference':c_ref,'refine_seed':m.refine_seed,
    'total_axis_changed_positive':sum(x['changed_axis_positive'] for q in steps.values() for x in q['image_supervision'])}
  if mode=='smoke':
   finished['native_task_id']=task;finished['attempt_dir']=a.name
  publish(a/'admission.json',finished)
  if mode=='smoke':publish(path(mode,phase)/'admission.json',finished)
 else:
  assert end==C.STEPS and verb=='fit'
  complete={'outcome':'COMPLETE','phase':phase,'new_successful_updates':end,'classification_reference':c_ref,'attempt_dir':a.name,'native_task_id':task,
     'checkpoint_sha256':last['checkpoint_sha256'],'seed_cls':m.cls_seed,'refine_seed':m.refine_seed,'final_ema':last['ema'],'source':source()}
  publish(a/'train-complete.json',complete)
  publish(path('formal',phase)/'train-complete.json',complete)
if __name__=='__main__':run()
