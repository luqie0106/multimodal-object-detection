"""Linux CPU subprocess regression for exact generated control/worker/recovery.

The true Swin-L E6 input/loader is covered separately. Here the real policy,
atomic writer/validator, native RNG/schedule helpers and cold optimizer load
are exercised by synthetic scalar AdamW. CUDA/training are never enabled.
"""
import hashlib,json,os,random,signal,shutil,subprocess,sys,tempfile,time,unittest
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

PREVIEW=Path(os.environ['L_OWNER_PREVIEW'])
sys.path.insert(0,str(PREVIEW/'code'))
import owner_epoch_hold as H
import owner_lctl as L
import recovery as R
import worker as W
import continue_entry as C
import formal as F

BASE='f'*64
APP='Sentinel_'+'a'*32
INV='d'*32

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fixture_state(epoch,params,opt,torch):
    cfg=F.config()
    return dict(kind='extension_epoch_training_state',epoch=epoch,update=epoch*700,
        parent_e6_sha256=BASE,extension_plan_sha256=F.digest(C.NEW),
        official_sha256=cfg['weights_sha256'],
        trainable_model_state={f'toy{i:03d}':q.detach().clone() for i,q in enumerate(params)},
        optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.tensor([13,25],dtype=torch.uint8),python_rng=random.getstate(),
        numpy_rng=W.E.capture_numpy())

def synthetic_start(path):
    import numpy as np,torch
    torch.set_num_threads(1);torch.manual_seed(45);np.random.seed(45);random.seed(45)
    params=[torch.nn.Parameter(torch.tensor([.5+i/1000])) for i in range(356)]
    opt=torch.optim.AdamW(params,lr=C.phase_lr(4899,C.proposed()),weight_decay=F.config()['weight_decay'],fused=True)
    for p in params:p.grad=torch.ones_like(p)
    opt.step()
    # Synthetic epoch clock only: production does not shorten training.
    for x in opt.state.values():x['step'].fill_(4900)
    torch.save(fixture_state(7,params,opt,torch),path)

def child_main(d,mode):
    import numpy as np,torch
    torch.set_num_threads(1)
    ctx=R.read(d)
    trained_ctx=W.C
    assert not torch.cuda.is_initialized()
    saved=R.seal_checkpoint
    if mode in ('bad_write','bad_after_e8'):
        saves_seen=0
        def crash_write(target,identity,writer,inspect):
            nonlocal saves_seen
            saves_seen+=1
            if mode=='bad_after_e8' and saves_seen==1:return saved(target,identity,writer,inspect)
            def broken(f):
                f.write(b'partial torch archive');f.flush();os.fsync(f.fileno())
                raise OSError('injected ordinary CPU checkpoint write failure')
            return saved(target,identity,broken,inspect)
        R.seal_checkpoint=crash_write
    def cpu_fit(a,p):
        start,end=C.SEGS[a.segment]
        d=torch.load(a.resume,mmap=True,weights_only=True,map_location='cpu')
        ct=C.boundary(d,F.config(),p,start,BASE)
        assert ct['update_completed']==(start-1)*700
        q=[torch.nn.Parameter(x.clone()) for x in d['trainable_model_state'].values()]
        opt=torch.optim.AdamW(q,lr=1e-6,weight_decay=F.config()['weight_decay'],fused=True)
        opt.load_state_dict(d['optimizer'])
        random.setstate(d['python_rng']);C.restore_numpy(np,d['numpy_rng']);torch.set_rng_state(d['torch_rng'])
        a.out.mkdir(mode=0o700)
        for e in range(start,end+1):
            u0=(e-1)*700
            ids=F.order(list(range(1400)),F.config()['seed'],e)
            lr=C.phase_lr(u0,p);opt.param_groups[0]['lr']=lr
            x=random.random()+float(np.random.rand())+float(torch.rand(()))
            for t in q:t.grad=torch.full_like(t,x)
            opt.step()
            assert {int(z['step']) for z in opt.state.values()}=={u0+1}
            R.publish(a.out/f'first-real-cpu-adamw-step-{e}.json',dict(epoch=e,step=u0+1,lr=lr,
              sampler=ids[:2],state_digest=W.sha((q,opt.state_dict()),torch),rng=W.sha(torch.get_rng_state(),torch)))
            if mode=='signal' or mode=='signal_after_e8' and e==9:
                (a.out/'READY-FOR-TEST-ONLY-SIGTERM').write_text('child owns only synthetic files\n')
                time.sleep(120)
            opt.param_groups[0]['lr']=C.phase_lr(e*700-1,p)
            for v in opt.state.values():v['step'].fill_(e*700)
            W.F.progress(a.out,dict(epoch=e,update=e*700))
            name=a.out/(f'epoch-{e:02d}-compact.ckpt' if e==end else 'last-complete-epoch.ckpt')
            W.F.atomic_torch_save(torch,name,fixture_state(e,q,opt,torch))
            # This is the same generated worker hook called from the actual
            # end-of-epoch native loop; the heavy CUDA loop is not run here.
            if C.EPOCH_END_HOOK(e,e*700):return 'OWNER_EPOCH_HOLD'
        R.publish(a.out/'segment-terminal.json',dict(status='SEGMENT_TRAIN_COMPLETE',
           absolute_updates=end*700,epoch=end,boundary_state_sha256=sha(name)))
    trained_ctx.main=cpu_fit
    W.teach(ctx)
    assert not torch.cuda.is_initialized()

def room(source,begin,parent,ordinal):
    p=parent/f'fixture-{ordinal}';p.mkdir(mode=0o700)
    shutil.copytree(PREVIEW/'code',p/'code')
    seg='7-10';end=10
    task=f'astra-codino-l-e24-continue-20261218a-decoupled-r{ordinal}'
    recipe=hashlib.sha256(str(ordinal).encode()).hexdigest();token=uuid4().hex
    ident=R.Identity(task+'-e10',recipe,end*700);out=p/'fit-attempt-0'
    rolling=p/'recovery-rolling';rolling.mkdir(mode=0o700)
    nonce=uuid4().hex;cl=dict(run=asdict(ident),attempt=0,nonce=nonce,unit='isolated-test')
    c=dict(identity=asdict(ident),parent_e6_sha256=BASE,segment=seg,claim=cl,source=str(source),source_sha256=sha(source),
       begin=begin,retry_checkpoint=None,permit=str(p/'stub-permit-not-for-gpu'),out=str(out),rolling=str(rolling),failure=str(p/'failure.json'),
       owner_epoch_hold=dict(request_path=str(p/'owner-epoch-hold.json'),task_id=task,run_token=token,launch_source_epoch=begin-1))
    R.publish(p/'config.json',c)
    return p,out,ident,c,token

def command(p,ctx,token,target):
    a=dict(scope=H.SCOPE,owner_authorization=APP,task_id=ctx['owner_epoch_hold']['task_id'],
           recipe_sha256=ctx['identity']['recipe_sha256'],run_token=token,request_nonce=uuid4().hex,target_epoch=target)
    R.publish(p/'owner-epoch-hold.json',a)
    return a

def run(p,mode='normal'):
    args=[sys.executable,'-Bu',__file__,'child',str(p/'config.json'),mode]
    # Ensure this real subprocess imports the independently generated copy.
    env=os.environ | dict(INVOCATION_ID=INV,L_OWNER_PREVIEW=str(p),CUDA_VISIBLE_DEVICES='')
    return subprocess.Popen(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)

class OwnerEpoch(unittest.TestCase):
 def test_ordinary_crash_prior_and_two_exact_cold_resumes(self):
  import torch
  with tempfile.TemporaryDirectory() as dr:
   d=Path(dr);s=d/'synthetic-e7.ckpt';synthetic_start(s)
   p,o,i,ctx,t=room(s,8,d,2);command(p,ctx,t,8)
   a=run(p);stdout,stderr=a.communicate(timeout=15);self.assertEqual(a.returncode,0,stderr)
   tr=R.read(o/'owner-hold-authenticated.json');cp=Path(tr['checkpoint'])
   self.assertTrue(tr['no_next_update'] and tr['no_auto_resume'])
   self.assertEqual((tr['epoch'],tr['absolute_update']),(8,5600))
   self.assertFalse((o/'first-real-cpu-adamw-step-9.json').exists())
   self.assertFalse((o/'segment-terminal.json').exists())
   self.assertFalse((o/'complete-authenticated.json').exists())
   self.assertEqual(tr['compact_sha256'],sha(cp))
   result=dict(raw_exit_code=0,result='success',signal=None,invocation=INV,unit='isolated-test',
        invocation_matched=True,completion_artifact_verified=True)
   self.assertEqual(R.classify(i,ctx['claim'],result,None,tr),H.OUTCOME)
   self.assertEqual(R.classify(i,ctx['claim'],result|{'completion_artifact_verified':False},None,tr),'INCOMPLETE_ZERO_EXIT')
   self.assertEqual(R.classify(i,ctx['claim'],result|{'signal':15},None,tr),'INTERRUPTED')
   resume=p/'resume-source.json'
   auth=dict(owner_activation='Sentinel_'+'c'*32,epoch=8,absolute_updates=5600,
             compact_sha256=tr['compact_sha256'],compact_checkpoint=tr['checkpoint'])
   R.publish(resume,auth)
   H.require_existing_source(tr,auth)
   self.assertRaises(H.RejectedRequest,H.require_existing_source,tr,auth|{'owner_activation':APP})
   # Ordinary write crash and external SIGTERM occur during a cold E9, after
   # actual AdamW update, not at a permitted complete epoch.
   for j,mode in enumerate(('bad_write','signal'),3):
    bad,bo,bi,bc,bt=room(cp,9,d,j)
    a=run(bad,mode)
    if mode=='signal':
     end=time.monotonic()+10
     while not (bo/'READY-FOR-TEST-ONLY-SIGTERM').exists() and a.poll() is None and time.monotonic()<end:time.sleep(.02)
     self.assertIsNone(a.poll())
     a.send_signal(signal.SIGTERM)
    _,stderr=a.communicate(timeout=15)
    self.assertEqual(a.returncode,-15) if mode=='signal' else self.assertIn('injected ordinary CPU checkpoint write failure',stderr)
    self.assertFalse((bo/'owner-hold-authenticated.json').exists())
    y=H.recoverable_epoch(base=5600,epoch=bo,source=cp,source_sha=tr['compact_sha256'],
          checkpoint_directory=bc['rolling'],inspect=lambda f:W.inspect_checkpoint(f,bc,torch),rec=R,identity=bi)
    self.assertEqual(y['compact_sha256'],tr['compact_sha256'])
    self.assertEqual(y['witness']['cursor'],{'update':5600,'next_epoch':9,'next_microbatch':0})
    self.assertEqual(y['witness']['state_sha256'],tr['witness']['state_sha256'])
   r,ro,ri,rc,rt=room(cp,9,d,5);command(r,rc,rt,9)
   a=run(r);_,err=a.communicate(timeout=15);self.assertEqual(a.returncode,0,err)
   on=R.read(ro/'owner-hold-authenticated.json')
   n=R.read(ro/'first-real-cpu-adamw-step-9.json')
   self.assertEqual(n,R.read(d/'fixture-4/fit-attempt-0/first-real-cpu-adamw-step-9.json'))
   self.assertEqual((n['step'],n['lr']),(5601,C.phase_lr(5600,C.proposed())))
   q,qo,qi,qc,qt=room(Path(on['checkpoint']),10,d,6);command(q,qc,qt,10)
   a=run(q);_,err=a.communicate(timeout=15);self.assertEqual(a.returncode,0,err)
   n=R.read(qo/'first-real-cpu-adamw-step-10.json')
   self.assertEqual((n['step'],n['lr']),(6301,C.phase_lr(6300,C.proposed())))
   self.assertEqual(R.read(qo/'owner-hold-authenticated.json')['absolute_update'],7000)
   self.assertFalse((qo/'segment-terminal.json').exists())
   self.assertEqual(sha(cp),tr['compact_sha256'])
   self.assertFalse(torch.cuda.is_initialized())

 def test_ordinary_fault_after_real_same_process_committed_boundary(self):
  import torch
  with tempfile.TemporaryDirectory() as dr:
   d=Path(dr);s=d/'synthetic-e7.ckpt';synthetic_start(s)
   for j,mode in enumerate(('bad_after_e8','signal_after_e8'),2):
    p,o,i,ctx,t=room(s,8,d,j)
    a=run(p,mode)
    if mode=='signal_after_e8':
     end=time.monotonic()+12
     while not (o/'READY-FOR-TEST-ONLY-SIGTERM').exists() and a.poll() is None and time.monotonic()<end:time.sleep(.02)
     self.assertIsNone(a.poll())
     a.send_signal(signal.SIGTERM)
    _,stderr=a.communicate(timeout=15)
    self.assertNotEqual(a.returncode,0)
    self.assertTrue((p/'recovery-rolling/update-000000005600.seal.json').is_file())
    self.assertFalse((p/'recovery-rolling/update-000000006300.seal.json').exists())
    m=R.read(p/'recovery-rolling/update-000000005600.seal.json')
    x=H.recoverable_epoch(base=4900,epoch=o,source=s,source_sha=sha(s),
         checkpoint_directory=ctx['rolling'],inspect=lambda f:W.inspect_checkpoint(f,ctx,torch),rec=R,identity=i)
    self.assertEqual(x['compact_sha256'],m['sha256'])
    self.assertEqual(x['witness'],m['witness'])
    self.assertEqual(x['absolute_update'],5600)
    self.assertEqual(x['witness']['next_lrs'],[C.phase_lr(5600,C.proposed())])
    self.assertFalse(x['no_next_update_claim']) # E9 may already have actual unsealed updates.
    self.assertTrue(x['no_auto_resume'])

 def test_runtime_command_exec_identity_malformed_or_stale_fails_without_moving_goal(self):
  with tempfile.TemporaryDirectory() as dr:
   d=Path(dr)/'astra-codino-l-e24-continue-20261218a-decoupled-r2';d.mkdir()
   task=d.name;t='b'*32
   for file,value in (('release.json',dict(id=task,epoch_control=H.SCOPE)),('handoff-permit.json',dict(epoch=7,absolute_updates=4900)),('run-claim.json',{})):
    R.publish(d/file,value)
   q=d/'state.json'
   R.publish(q,dict(tasks=[dict(spec=dict(id=task),status='running',run_token=t)],
                    release_fence=dict(id=task,gpu=True,token=t)))
   z=L.request_next_epoch(d,8,APP,q)
   x=d/'owner-epoch-hold.json';s=dict(task_id=task,recipe_sha256=sha(d/'release.json'),run_token=t,source_epoch=7)
   self.assertIsNone(H.decision(x,**s,completed_epoch=7))
   self.assertEqual(H.decision(x,**s,completed_epoch=8)[1],z['request_sha256'])
   self.assertRaises(H.RejectedRequest,lambda:H.decision(x,**s,completed_epoch=9))
   self.assertRaises(H.RejectedRequest,lambda:H.decision(x,**(s|{'run_token':'c'*32}),completed_epoch=8))
   self.assertRaises(FileExistsError,L.request_next_epoch,d,9,APP,q)
   self.assertEqual(sha(x),z['request_sha256'])
   x.chmod(0o644);self.assertRaises(H.RejectedRequest,H.read_request,x);x.unlink()
   x.write_text('{"scope":"x","scope":"y"}');x.chmod(0o600)
   self.assertRaises(H.RejectedRequest,H.read_request,x)
   x.unlink();x.write_text('{"target_epoch":NaN}');x.chmod(0o600)
   self.assertRaises(H.RejectedRequest,H.read_request,x)

 def test_external_e7_budget_uses_all_actual_lease_and_typed_retry_never_oversteps_hold(self):
  base=dict(outcome='EXTENSION_STOP',verified_gpu_release=True,charged_wall_s=1913.507,
       charged_train_and_publisher_gpu_lock_s=0.308,charged_cpu_s=3801.1828)
  self.assertEqual(H.prior_debit(base,'L_OWNER_AUTHORIZED_RESUME_FROM_RELEASED_R1_E7'),
       dict(charged_wall_s=1913.507,charged_train_and_publisher_gpu_lock_s=1913.507,charged_cpu_s=3801.1828))
  self.assertEqual(H.prior_debit(base,'L_OTHER')['charged_train_and_publisher_gpu_lock_s'],0.308)
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);p=d/'owner-epoch-hold.json'
   r=dict(scope=H.SCOPE,owner_authorization=APP,task_id='fixture',recipe_sha256='a'*64,
           run_token='b'*32,request_nonce='c'*32,target_epoch=8)
   R.publish(p,r)
   args=dict(task_id='fixture',recipe_sha256='a'*64,run_token='b'*32,source_epoch=7)
   self.assertTrue(H.reached_before_typed_retry(p,**args,selected_epoch=8))
   self.assertFalse(H.reached_before_typed_retry(p,**args,selected_epoch=7))
   self.assertFalse(H.reached_before_typed_retry(p,**(args|{'run_token':'d'*32}),selected_epoch=8))

 def test_generic_enqueue_actual_native_cli_isolated_preserves_manual_pause(self):
  # The test wrapper calls the same current native queue CLI with a throwaway
  # --root. No actual queue, GPU worker, or systemd service is started.
  queue_source=Path(os.environ['L_NATIVE_QUEUE_SOURCE'])
  with tempfile.TemporaryDirectory() as dr:
   d=Path(dr);q=d/'queue';q.mkdir()
   f=q/'q';f.write_text(f'#!/bin/sh\nexec "/usr/bin/python3" -Bu "{queue_source}" --root "{q}" "$@"\n');f.chmod(0o700)
   past='synthetic-authenticated-prior';tag='astra-codino-l-e24-continue-20261218a-decoupled-r2'
   R.publish(q/'state.json',dict(paused=True,pause_policy={'manual':True,'system':None},tasks=[{
      'spec':{'id':past,'directory':str(d/'past')},'status':'done','stage':1}]))
   r=d/tag;r.mkdir()
   h=dict(new_id=tag,owner_activation=APP)
   R.publish(r/'handoff-permit.json',h)
   R.publish(r/'release.json',dict(id=tag,owner_activation=APP,handoff_permit_sha256=sha(r/'handoff-permit.json')))
   spec=dict(id=tag,authorized=True,authorization=APP,after=[past],gpu=True,cwd=str(d),directory=str(r/'fifo'),
        stages=[dict(name='fixture-gpu-disabled-no-start',argv=['/bin/false',sha(r/'release.json')])])
   R.publish(r/'fifo-spec.json',spec)
   before=L.Q;L.Q=q
   try:x=L.enqueue(r,APP)
   finally:L.Q=before
   self.assertEqual(x['actual_queue_status'],'queued')
   self.assertTrue(x['global_pause_retained'] and x['no_implicit_queue_unpause'])
   self.assertEqual([a['spec']['id'] for a in R.read(q/'state.json')['tasks']],[past,tag])

if __name__=='__main__':
 if sys.argv[1:2]==['child']:
  child_main(Path(sys.argv[2]),sys.argv[3])
 else:
  os.umask(0o077)
  unittest.main()
