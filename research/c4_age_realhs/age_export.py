"""Same historical EMA-age weight transform, one native FP32 1024 view per official RGB image."""
import fcntl,hashlib,gzip,math,os,sys,time,importlib.util
from sealed import *
from age_preflight import PINS
from PIL import Image
import torch

def run():
 fd=int(os.environ['MMD_GPU_LOCK_FD'])
 assert os.path.samestat(os.fstat(fd),os.stat(ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'))
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 end=float(os.environ['K_STAGE_DEADLINE'])
 a=read(RUN/'age_preflight.json'); prev=read(RUN/'anchor_fusion.json')
 assert a['exit_code']==0 and a['beta']==BETA and a['weights']==[E100,E120] and prev['original_s0_exact_images']==1000
 for k,(p,h) in PINS.items():
  q=a['assets'][k];assert str(p)==q['path'] and h==q['sha256'] and stamp(p)==q['stat'],k
 assert sha(AGE/'gpu.py')==PINS['historical_combine'][1] and sha(TEST_ID)==CONTRACTS['identity_sha']
 sys.path[:0]=[str(AGE),str(ROOT)]
 spec=importlib.util.spec_from_file_location('archived_ema_age',AGE/'gpu.py')
 hist=importlib.util.module_from_spec(spec);spec.loader.exec_module(hist)
 assert hist.paths[100]==C4_OLD100/'epoch100.pth' and hist.paths[120]==C4_OLD120/'epoch120.pth'
 assert ROOT/hist.F.DEFAULTS['C4']['source']==SOURCE_C4 and ROOT/hist.F.DEFAULTS['C4']['config']==C4_CONFIG
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 free,total=torch.cuda.mem_get_info()
 assert free>=LIM['reserved']
 torch.cuda.set_per_process_memory_fraction(min(1.0,LIM['reserved']/total))
 torch.cuda.reset_peak_memory_stats()
 clock=time.monotonic;t0=clock()
 later,earlier=hist.state(120),hist.state(100)
 assert len(later)==1441 and later.keys()==earlier.keys()
 assert all(t.shape==earlier[k].shape and t.dtype==earlier[k].dtype for k,t in later.items())
 w=hist.combine(later,earlier,BETA)
 del earlier
 h=hashlib.sha256()
 for k,t in w.items():
  assert not t.is_floating_point() or t.dtype==torch.float32
  h.update(k.encode());h.update(t.detach().contiguous().numpy().tobytes())
 atomic(RUN/'age_weights.json',dict(tensors=len(w),sha256=h.hexdigest(),checkpoint_sha256=[E100,E120],beta=BETA,
        formula='(1+beta)*E120-beta*E100 in FP64, cast original dtype; endpoint spatial/integer constants and BN variance check',
        dtype='FP32 inference; no autocast or TF32; BN unchanged except frozen combine'))
 m=read(TEST_ID);items=[]
 for name in m['official_visible_ids']:
  p=TEST/name;s=Path(name).stem;q=a['images'][s]
  assert q['name']==name and q['stat']==stamp(p) and p.resolve(strict=True).parent==(TEST/'visible').resolve(strict=True)
  items.append((s,p,*q['wh']))
 assert len(items)==len(a['images'])==1000
 rows={}
 live=RUN/'candidates-incomplete.jsonl.gz'
 receipt={}
 with gzip.open(live,'wt',compresslevel=1) as out:
  for i,(s,r) in enumerate(hist.c4(w,items,False,receipt),1):
   assert s not in rows and s==items[i-1][0] and len(r)<=300
   for b in r:
    assert len(b)==6 and type(b[0]) is int and 0<=b[0]<12 and all(math.isfinite(v) and 0<=v<=1 for v in b[1:]) and b[3]>0 and b[4]>0
   rows[s]=r
   out.write(json.dumps([s,r],allow_nan=False,separators=(',',':'))+'\n')
   now=clock(); mem=torch.cuda.max_memory_reserved()
   assert mem<=LIM['reserved'] and now+1<end,'C4-AGE GPU resource ceiling'
   if i==8:t8=now
   if i==32:
    projected=(now-t8)/24*(1000-32)*1.2+15; rem=end-now
    ad=dict(images=i,remaining_s=rem,projected_s=projected,reserved=mem,passed=projected<rem)
    atomic(RUN/'age_export_admission.json',ad);print('C4-AGE first32',ad,flush=True)
    assert ad['passed'],'C4-AGE projected beyond fixed GPU budget'
   if i%100==0: print('AGE_EXPORT',i,flush=True)
 assert set(rows)==set(a['images']) and not receipt
 torch.cuda.synchronize()
 target=RUN/'candidates.json.gz';tmp=RUN/'candidates.pending.gz'
 with gzip.open(tmp,'wt',compresslevel=1) as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
 tmp.replace(target)
 live.unlink()
 atomic(RUN/'age_export.json',dict(images=1000,rows=sum(map(len,rows.values())),forward_calls=1000,
        labels_read=False,bn_recalibration=False,detector_training=False,preflight_sha=sha(RUN/'age_preflight.json'),
        candidate_sha256=sha(target),checkpoint_sha256=[E100,E120],beta=BETA,derived_ema_sha256=h.hexdigest(),
        reserved=torch.cuda.max_memory_reserved(),native_contract='RGB 1024x1024 FP32 to FP32 QueryClass-Top300 normalized clipped xywh, no native NMS',
        wall_seconds=clock()-t0, exit_code=0))

if __name__=='__main__':run()
