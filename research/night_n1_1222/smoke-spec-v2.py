"""N1 R5 spec generator; stdout only except for its smoke lane terminal."""
import hashlib,json,os,sys
from pathlib import Path

H=Path.home();R=H/'projects/mmd';D=H/'.local/share/mmd-q-ssd-20261221/cli-night-1222/n1-freeanchor'
AUTH='Sentinel_17421a51258c8191a5cd776a6cafdb85 + Sentinel_f614205b7d488191b611c7de6cf1f361: 8400x4 N1 FreeAnchor FP32; 14h planning only, no clock termination'
CONTRACT='46806bce35e5bf98c468adea6cd7dae73f2c56d9'
REV='9d02d717e9ae52211146b24bf0be245cea6d1e9f6bbb12c0d08b08ef4fbb37e7'
CPU_REV='2b47720de3e1b0d4ffde04a7b7f4701519968e64fe741740148308b68c49e8de'
ARMS='TCHS'
def read(x):return json.loads(x.read_bytes())
def sha(p):
 v=hashlib.sha256()
 with p.open('rb') as f:
  for y in iter(lambda:f.read(1<<20),b''):v.update(y)
 return v.hexdigest()
def stage(mode,k,phase):
 a=['/bin/bash',str(D/'code/smoke-entry-v2.sh'),mode,k,phase]
 return {'name':k+'-'+phase,'argv':a,'resume_argv':a}
def spec(k):
 mode='smoke' if k=='smoke' else 'formal'
 entries=[stage(mode,a,p) for a in ARMS for p in ('pilot1','pilot2')]+[stage(mode,'all','complete')] if k=='smoke' else [stage(mode,k,p) for p in ('fit','export')]
 end=D/'smoke-terminal-r2.json' if k=='smoke' else D/'formal'/k/'gpu-terminal.json'
 before={'T':'smoke','C':'t','H':'c','S':'h'}
 after=[] if k=='smoke' else ['dot-night-1222-n1-freeanchor-'+before[k]]
 obj=dict(id='dot-night-1222-n1-freeanchor-smoke-r2',authorized=True,authorization=AUTH,cwd=str(R),directory=str(D/'r5'/'smoke-r2'),
           gpu=True,after=after,requires_artifacts=[],env=dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
           stages=entries,terminal_receipt=str(end),complete_outcomes=['COMPLETE'])
 print(json.dumps(obj,indent=2),flush=True)
def confirm(mode,arm,expected):
 a=D/mode/arm;proof=read(a/'admission.json');assert proof['effective_updates']==expected and proof['arm']==arm and proof['mode']==mode and proof['outcome']=='COMPLETE'
 terminal=a/'native/export-complete.json';q=read(terminal)
 assert q['mode']==mode and q['arm']==arm and q['images']==1 and q['labels_read'] is False and q['checkpoint_sha256']==proof['checkpoint_sha256'] and sha(terminal)==proof['native_export_sha256']
 key,nextsha=next(iter(q['shard_sha256'].items()));assert sha(a/'native'/(key+'.json.gz'))==nextsha
 generations=list((a/'train').glob('step-%05d-*.json'%expected))
 links=[read(g) for g in generations];valid=[v for v in links if v['sha256']==proof['checkpoint_sha256']]
 assert len(valid)==1 and valid[0]['program']==(CPU_REV if mode=='cpu' else REV) and valid[0]['independent_cpu_read']
 assert proof['peak_reserved']<=int(7.6*(1<<30));return proof
def smoke_terminal():
 p={};init=set();order=set()
 for a in ARMS:
  c=confirm('cpu',a,2);g=confirm('smoke',a,32)
  assert g['first_checkpoint']!=c['first_checkpoint'] and c['checkpoint_sha256']!=g['checkpoint_sha256']
  assert g['initial_model']==c['initial_model'] and g['parent_head']==c['parent_head'] and g['next_batch']==c['next_batch']
  assert g['swapped_best_total']>0
  p[a]=g;init.add(g['initial_model']);order.add(tuple(g['next_batch']))
 assert len(init)==len(order)==1
 z={'outcome':'COMPLETE','mode':'smoke','program':REV,'contract':CONTRACT,'maximum_reserved':max(v['peak_reserved'] for v in p.values()),'observed':p,'soft_window_only':True}
 b=(json.dumps(z,sort_keys=True,separators=(',',':'))+'\n').encode();f=D/'smoke-terminal-r2.json'
 if f.exists():assert f.read_bytes()==b;return
 tmp=f.with_suffix('.pending.'+str(os.getpid()))
 with tmp.open('xb') as io:io.write(b);io.flush();os.fsync(io.fileno())
 os.link(tmp,f);tmp.unlink()
def validate_existing_native(a):
 p=D/'formal'/a;t=read(p/'gpu-terminal.json');f=p/'export/export-complete.json';g=read(f)
 assert t['outcome']=='COMPLETE' and t['arm']==a and g['arm']==a and t['native_export_sha256']==sha(f) and t['checkpoint_sha256']==g['checkpoint_sha256'] and g['images']==600 and not g['labels_read'] and len(g['shard_sha256'])==600
 assert all(sha(f.parent/(s+'.json.gz'))==h for s,h in g['shard_sha256'].items())
 print(t)
if __name__=='__main__':
 k=sys.argv[1];assert sha(D/'code/engine-cuda-v2.py')==REV
 if k=='smoke-terminal':smoke_terminal()
 elif k=='verify-export':validate_existing_native(sys.argv[2])
 else:
  assert k=='smoke'
  spec(k)
