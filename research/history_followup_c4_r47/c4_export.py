"""The two approved endpoint exports. No fitting, calibration or Test1000."""
from frozen import *
import gc,gzip,math,re,sys,time,resource
from pathlib import Path

def cpu():
 a=resource.getrusage(resource.RUSAGE_SELF)
 return a.ru_utime+a.ru_stime

def wm(t):return int(t.numel()) if hasattr(t,'numel') else 0

def fp(ema):
 h=hashlib.sha256()
 for k,t in ema.items():
  assert t.device.type=='cpu' and (not t.is_floating_point() or str(t.dtype)=='torch.float32'),k
  h.update(k.encode());h.update(t.detach().contiguous().numpy().tobytes())
 return h.hexdigest()

def load(e,torch):
 p=IN/'train/epoch100.pth' if e==100 else TRAIN/f'epoch{e:03d}.pth'
 assert p.stat().st_size==1003827690
 check(p,str(e))
 v=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
 assert v['last_epoch']==e-1 and v['ema']['updates']==CHRON[e]
 w=v['ema']['module']
 assert len(w)==1441 and all(k in v['model'] and x.shape==v['model'][k].shape for k,x in w.items())
 if e==100:
  assert fp(w)=='a9c0bdfaa3d76d4059d7c967170564d7d56239aa1ea55ea3a2e8be627a4964ea'
 return w

def run(deadline):
 assert Path.cwd()==R and os.getenv('INVOCATION_ID')
 begin=time.monotonic()
 sys.path.insert(0,str(AD))
 from admission import RuntimeGuard
 def guardlog(q):
  with (D/'pressure.jsonl').open('a') as f:f.write(json.dumps(q,allow_nan=False)+'\n')
 rt=RuntimeGuard(guardlog)
 for p,k in [(FX/'frozen_export.py','adapter'),(FX/'flip_rules.py','flip_policy'),(FZ/'freeze.json','source_manifest'),
             (R/'research/r43_production/native_runtime.py','native'),(IN/'train/effective_config.yml','config'),
             (IN/'endpoint/report.json','bank_report'),(IN/'endpoint/candidates.json.gz','bank'),
             (IN/'train/epochs.jsonl','epochs'),(IN/'train/complete.json','final'),
             (TRAIN/'provenance.json','provenance'),(R/'runs/data/mmd-r11-coco/val.json','h600'),
             (R/'runs/research/ema1212/gpu.py','ema_history')]:
  check(p,k)
 f=rd(FZ/'freeze.json'); assert f['config_sha256']==PINS['config'] and len(f['source_files'])==98
 for pp,h in f['source_files'].items():
  p=FZ/'source/DEIM'/pp
  assert p.resolve().is_relative_to(FZ/'source/DEIM');check(p,h)
 prov=rd(TRAIN/'provenance.json')['identity']
 assert (prov['upstream_commit'],prov['training_images'],prov['validation_images'],prov['epochs'])==('09d35d53d39ee3145a1e61e3a989b28b9468d1dd',1400,600,100)
 vals=[json.loads(x) for x in (IN/'train/epochs.jsonl').read_text().splitlines()]
 assert [x['epoch'] for x in vals]==list(range(1,101))
 assert all(vals[e-1]['ema_updates']==n and vals[e-1]['optimizer_steps_max']==n for e,n in CHRON.items())
 sys.path[:0]=[str(R),str(R/'runs/research/ema1212'),str(FX)]
 import gpu as H
 import frozen_export as F
 import torch,torchvision
 from PIL import Image
 assert Path(H.__file__).resolve()==R/'runs/research/ema1212/gpu.py'
 assert (torch.__version__,torchvision.__version__)==('2.7.1+cu128','0.22.1+cu128')
 torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
 report=rd(IN/'endpoint/report.json')
 assert report['candidate_sha256']==PINS['bank'] and report['checkpoint_sha256']==PINS['100'] and report['split']=='H600'
 assert report['classes']==F.CLASSES and report['candidate_contract']['precision']=='FP32'
 doc=rd(R/'runs/data/mmd-r11-coco/val.json')
 items=[(Path(x['file_name']).stem,R/'datasets/Train2000/visible'/x['file_name'],int(x['width']),int(x['height'])) for x in doc['images']]
 assert len(items)==600 and len({s for s,*_ in items})==600 and {s for s,*_ in items}==set(report['image_stems'])
 hm=report['export_identity']['images']; assert set(hm)=={p.name for _,p,*_ in items}
 assert not ({s for s,*_ in items}&set(prov['data']['train']['stems']))
 def ident(sub):
  for s,p,w,h in sub:
   assert p.parent==R/'datasets/Train2000/visible' and p.resolve(strict=True).is_relative_to(p.parent.resolve())
   assert list(report['dimensions'][s])==[w,h]
   check(p,hm[p.name]);rt.check()
 def cap():
  rt.check()
  if time.monotonic()+1>=deadline or torch.cuda.max_memory_reserved()>LIMITS['vram']:raise TimeoutError('GPU envelope')
 def stream(w,sub):
  for s,r in H.c4(w,sub,False,{}):
   if len(r)>300 or any(len(x)!=6 or type(x[0]) is not int or x[0] not in range(12) or not all(math.isfinite(q) and 0<=q<=1 for q in x[1:]) or x[3]<=0 or x[4]<=0 for x in r):raise ValueError('native rows')
   cap();yield s,r
 free,total=torch.cuda.mem_get_info(); assert free>=LIMITS['vram']
 # This is an inference envelope already authorized by the owner, not artificial training telemetry.
 torch.cuda.set_per_process_memory_fraction(min(1.,LIMITS['vram']/total))
 torch.cuda.reset_peak_memory_stats()
 with gzip.open(IN/'endpoint/candidates.json.gz','rt') as f:ref=json.load(f)
 sub=items[:16]; ident(sub);w=load(100,torch);got=dict(stream(w,sub));del w
 witness=F.parity('C4',got,ref)
 emit(D/'witness.json',dict(**witness,native_top300_identical=all(got[s]==ref[s] for s in got),
                        disclosure='historical cross-device NMS70 parity, not bit-identical bank'))
 if not witness['passed']:raise ValueError('original C4 E100 witness')
 del got,ref;gc.collect(); torch.cuda.empty_cache()
 # Image content hashes are checked before any use. Read each input once here, once per forward.
 ident(items[16:]); cap()
 endpoints={}
 for e in (25,50):
  et=time.monotonic();w=load(e,torch)
  p=D/f'c4-e{e}.pending.gz';j=D/f'c4-e{e}.json.gz'
  refs={};t16=None
  for i,(k,b) in enumerate(stream(w,items),1):
   assert k==items[i-1][0]
   refs[k]=b
   if i==16:t16=time.monotonic()
   if i==32:
    remain=600-i+(600 if e==25 else 0)
    projection=1.15*(time.monotonic()-t16)*remain/16+(16 if e==25 else 8)
    passed=time.monotonic()+projection<deadline
    emit(D/f'c4-e{e}-admission.json',dict(reused_first_32=True,projected_remaining_s=projection,
         actual_remaining_s=deadline-time.monotonic(),passed=passed,peak_reserved=torch.cuda.max_memory_reserved()))
    if not passed:raise TimeoutError('no budget for approved endpoints without reducing scope')
  del w;gc.collect()
  assert len(refs)==600
  with gzip.open(p,'wt',compresslevel=1) as f:json.dump(refs,f,separators=(',',':'),allow_nan=False)
  os.link(p,j);p.unlink()
  emit(D/f'c4-e{e}.json',dict(outcome='SEALED_C4_ENDPOINT',checkpoint=PINS[str(e)],epoch=e,ema_updates=CHRON[e],
     candidates_sha256=sha(j),images=len(refs),rows=sum(map(len,refs.values())),forward_calls=600,elapsed_s=time.monotonic()-et,
     train=False,selection=False,test1000=False,contract=report['candidate_contract']|{'weights':f'E{e}-EMA'}))
  del refs
  endpoints[str(e)]=sha(D/f'c4-e{e}.json')
  cap()
 torch.cuda.synchronize()
 emit(D/'gpu-result.json',dict(outcome='SEALED_C4_TWO',endpoints=endpoints,cpu_s=cpu(),wall_s=time.monotonic()-begin,
    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),no_test1000=True,no_training=True))
if __name__=='__main__':run(float(sys.argv[1]))
