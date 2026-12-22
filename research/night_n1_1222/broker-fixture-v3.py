"""No GPU, no R5 queue write: verify the exact deployed broker reader against formal publisher."""
import importlib.util,json,os,sys,time
from pathlib import Path
D=Path.home()/'.local/share/mmd-q-ssd-20261221/cli-night-1222/n1-freeanchor'
R=Path.home()/'projects/mmd'
sys.path.insert(0,str(R/'runs/ops/training-queue/deploy-queue-restart-20261220a-r5'))
import restart_checkpoint as broker
def mod(name):
 p=D/'code'/(name+'.py');s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
n=mod('formal-recovery-v3');sp=mod('formal-spec-v3')
x=D/'tmp/r5-checkpoint-fixture-committed-v3'
assert not x.exists()
n.D=x
root=x/'formal/T/train';root.mkdir(parents=True)
spec=sp.spec('T');spec['directory']=str(root)
token='9a'*16;other='8b'*16
started=time.time_ns();time.sleep(.05) # separate the fixture from the NTFS kernel timestamp tick
g=root/'step-00032-parser-probe.pt';g.write_bytes(b'parser-only immutable single-generation bytes\n'*32)
meta=dict(checkpoint=g.name,step=32,bytes=g.stat().st_size,sha256=n.sha(g))
meta.update(program=n.runner_fingerprint(),arm='T',mode='formal',independent_cpu_read=True)
n.emit(g.with_suffix('.json'),meta)
os.environ['MMD_QUEUE_RUN_TOKEN']=token
try:n.committed_fit(root,'T')
except FileNotFoundError:pass
else:raise AssertionError('missing committed pointer must not resume')
n.committed_R5(root,g,meta,'T','fit')
assert n.committed_fit(root,'T')==(g,meta)
pointer=broker.inspect(dict(spec=spec,stage=0),token,started)
assert pointer['sha256']==meta['sha256'] and pointer['path']==str(g)
for name,v in zip(('MMD_QUEUE_RESTART_CHECKPOINT','MMD_QUEUE_RESTART_CHECKPOINT_SHA256','MMD_QUEUE_RESTART_STEP'),(pointer['path'],pointer['sha256'],'32')):os.environ[name]=v
assert n.broker_resume(root)==(g,meta)
n.committed_R5(root,g,meta,'T','export')
assert broker.inspect(dict(spec=spec,stage=1),token,started)['path']==str(g)
def bail(fn):
 try:fn()
 except (ValueError,AssertionError):return True
 return False
assert bail(lambda:broker.inspect(dict(spec=spec,stage=0),other,started))
os.environ['MMD_QUEUE_RESTART_STEP']='31'
assert bail(lambda:n.broker_resume(root))
g.write_bytes(g.read_bytes()[::-1])
assert bail(lambda:broker.inspect(dict(spec=spec,stage=0),token,started))
out={'mode':'fixture_only_not_queued','formal_sha256':n.sha(D/'code/formal-recovery-v3.py'),'actual_broker_validator_sha256':n.sha(Path(broker.__file__)),
     'fit_pointer_verified':True,'rejects_orphan_generation_for_manual_resume':True,'export_pointer_verified':True,'one_exact_resume_handoff_verified':True,'rejects_wrong_token_wrong_step_and_corrupt_bytes':True}
n.emit(x/'receipt.json',out)
print(json.dumps(out),flush=True)
