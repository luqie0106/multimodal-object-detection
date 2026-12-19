"""Tiny synthetic payloads through the deployed L worker's real save/inspect/path hooks."""
import json,os,random,sys,tempfile,time
from pathlib import Path
import torch

torch.set_num_threads(1)
assert not torch.cuda.is_initialized() and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,sys.argv[1])
import worker as W
R,C,F=W.R,W.C,W.F
from dataclasses import asdict
ctx_id=R.Identity('swinl-cpu-publication-probe','f'*64,7000)
parent='7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09'
official=F.config()['weights_sha256']
p=C.proposed();h=F.digest(C.NEW);g=F.config()['weight_decay']
previous_progress=F.progress
previous_main=C.main
previous_publish=R.publish
oldseg=C.SEGS['7-10']
outcome={}
os.environ['INVOCATION_ID']='2'*32

def payload(ep):
 n=ep*700
 return dict(kind='extension_epoch_training_state',epoch=ep,update=n,
             parent_e6_sha256=parent,extension_plan_sha256=h,official_sha256=official,
             trainable_model_state={f'x{i}':torch.tensor([float(i)]) for i in range(356)},
             optimizer=dict(param_groups=[dict(fused=True,params=list(range(356)),betas=(.9,.999),eps=1e-8,weight_decay=g,lr=C.phase_lr(n-1,p))],
                     state={i:dict(step=torch.tensor(float(n)),exp_avg=torch.zeros(1),exp_avg_sq=torch.ones(1)) for i in range(356)}),
             python_rng=random.Random(ep).getstate(),numpy_rng=W.E.capture_numpy(),
             torch_rng=torch.get_rng_state(),
             # Synthetic CUDA bytes only for the real CPU schema check. No device use.
             cuda_rng=torch.tensor([5,6],dtype=torch.uint8))

def trial(root,interruption):
 root.mkdir();ctx=dict(identity=asdict(ctx_id),parent_e6_sha256=parent,segment='7-10',begin=7,
                       claim={'attempt':0,'nonce':'3'*32},out=str(root/'fit'),rolling=str(root/'r'),
                       permit=str(root/'unused.json'),source=str(root/'untouched-e6.ckpt'),
                       source_sha256=parent,failure=str(root/'fault.json'))
 (root/'r').mkdir()
 observed=[]
 def pub(path,val):
  if path.name=='update-000000006300.seal.json' and interruption:
   raise OSError('synthetic fault after data publication and before durable marker')
  a=previous_publish(path,val)
  if path.name.endswith('.seal.json'):
   observed.append(len(list(path.parent.glob('*.seal.json'))))
  return a
 def fake_train(args,plan):
  args.out.mkdir()
  for epoch in (7,8,9,10):
   n=epoch*700
   F.progress(args.out,dict(update=n,epoch=epoch))
   dst=args.out/(f'epoch-{epoch:02d}-compact.ckpt' if epoch==10 else 'last-complete-epoch.ckpt')
   F.atomic_torch_save(torch,dst,payload(epoch))
   sealed=list((root/'r').glob('*.seal.json'))
   assert len(sealed)==1 and sealed[0].name==f'update-{n:012d}.seal.json'
  previous_publish(args.out/'segment-terminal.json',dict(absolute_updates=7000,boundary_state_sha256=F.digest(dst)))
 def stub_progress(o,d):
  o.joinpath('cpu-probe-progress.log').open('a').write(str(d['update'])+'\n')
 F.progress=stub_progress;C.main=fake_train;R.publish=pub
 try:
  W.teach(ctx)
  assert not interruption
  it=next((root/'r').glob('*.seal.json'));b=R.read(it);ck=it.parent/b['payload']
  assert (root/'fit'/'epoch-10-compact.ckpt').samefile(ck)
  assert R.pinned_bytes(ck,lambda f:W.inspect_checkpoint(f,ctx,torch),ctx_id)['witness']['cursor']['update']==7000
  assert (root/'fit'/'complete-authenticated.json').exists()
  outcome['normal']=dict(two_generation_publish_counts=observed,retained_steady=1,
                         milestone_separate_hardlink=True,latest_boundary=7000)
 except OSError:
  assert interruption
  z=R.latest(root/'r',ctx_id,6300,lambda f:W.inspect_checkpoint(f,ctx,torch))
  assert z['witness']['cursor']['update']==5600
  assert len(list((root/'r').glob('*.seal.json')))==1
  assert (root/'r'/'update-000000006300.ckpt').is_file()
  assert not (root/'r'/'update-000000006300.seal.json').exists()
  outcome['simulated_interruption']=dict(latest_reopened=5600,
                     unpublished_data_ignored=True,preserved_previous=True,two_generation_publish_counts=observed)
 finally:
  F.progress=previous_progress;C.main=previous_main;R.publish=previous_publish
  C.SEGS['7-10']=oldseg

with tempfile.TemporaryDirectory(prefix='l-checkpoint-cpu-probe-',dir='/tmp') as d:
 root=Path(d)
 trial(root/'healthy',False)
 trial(root/'interrupted',True)
assert not torch.cuda.is_initialized()
print(json.dumps(dict(status='PASS_REAL_DEPLOYED_SAVE_AND_REOPEN_WITH_SYNTHETIC_TENSORS',
      cpu_only=True,real_GPU_training=False,real_e6_rewritten=False,**outcome),indent=2))
