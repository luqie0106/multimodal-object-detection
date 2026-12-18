"""One fixed three-route mature H600 replay. Read only signed caches, no CUDA or Test1000."""
import os,sys,time,resource,collections,json
from pathlib import Path
from dataclasses import replace
import importlib.util
from e05_competition_eval import Box, iou,top_predictions
out=Path(sys.argv[1]).resolve();t0=time.monotonic()
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
root=Path.cwd()
path=root/'runs/research/mature-replay-20261217a/joint/core.py'
import hashlib
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(path)=='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
spec=importlib.util.spec_from_file_location('sealed_joint',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.OUT=out
base=root/'runs/research/ecdet-highres-fullimage-recovery-20261217a/result/1280-clock'
meta=json.loads((base/'metadata.json').read_bytes())
assert meta['side']==1280 and meta['updates']==7569 and meta['model_sha256']=='a55e9624558587c19d089e9b077049751460e8c108cc44fe88c70a951eef04ac'
bank=base/'fixed_pool/ecdet-rows.json.gz'
assert sha(bank)=='39c84f544bc5c82a5525acf2baf90c5bd1353bb3b321e3527a831ede3705530a'
new=m.take(m.P.read(bank),thr=.7,minp=.001)
del meta
ix=m.labels.index('XFinal');assert m.ww[ix]==4 and m.spec['replace_stream']=='XFinal'
stats={}
for name,leftw in [('P2E2',38.5),('P13E2',42.5)]:
 m.switch(name);assert sum(m.ww)==leftw
 W=m.ww.tolist()
 arms=['add2','replace_xfinal4','late_native_max1']
 rows={k:{} for k in arms};changes=collections.Counter()
 def compose(per,s,weights):
  fused=m.fuse(per,.75,weights)
  pool,k=m.make_pool(fused,m.c4[s],m.best[s],sum(weights),m.cfg['best_weight'])
  q=m.np.clip(m.heads[m.fold[s]].predict(m.pool_features(pool,per[m.ix['R6']],per[m.ix['R7']],k,'TransferExpanded')),.001,1.)
  ranked=[replace(b,confidence=float(m.np.sqrt(b.confidence*v))) for b,v in zip(pool,q)]
  return m.submit(m.nms(ranked,.90),0)
 for i,s in enumerate(m.stems,1):
  pp=[v[s] for _,v,_ in m.streams]
  assert compose(pp,s,W)==m.refs[name][s],(name,s,'exact reference')
  rows['add2'][s]=compose(pp+[new[s]],s,W+[2.])
  rep=pp.copy();rep[ix]=new[s]
  rows['replace_xfinal4'][s]=compose(rep,s,W)
  anchor=m.refs[name][s]
  candidates=[Box(y.category,y.xywh,y.confidence*2./leftw) for y in new[s] if y.confidence>=.50 and
              not any(y.category==b.category and iou(y.xyxy,b.xyxy)>=.70 for b in anchor)]
  add=[]
  if candidates:
   k=m.np.ones(len(candidates),dtype=m.np.int64)
   u=m.np.clip(m.heads[m.fold[s]].predict(m.pool_features(candidates,pp[m.ix['R6']],pp[m.ix['R7']],k,'TransferExpanded')),.001,1.)
   z=max((replace(b,confidence=float(m.np.sqrt(b.confidence*v))) for b,v in zip(candidates,u)),key=lambda b:b.confidence)
   if len(anchor)<100 or z.confidence>anchor[-1].confidence:
    add=[z]
    changes['native_insertions']+=1;changes['native_displacements']+=int(len(anchor)>=100)
  rows['late_native_max1'][s]=top_predictions(anchor+add) if add else anchor
  if i%50==0:
   m.memcheck()
   print(name,i,flush=True)
 assert all(len(v)==600 and max(map(len,v.values()))<=100 for v in rows.values())
 ref=m.evaluate(m.refs[name],name+'-reference')
 dst={}
 for k,pred in rows.items():
  y=m.evaluate(pred,name+'-'+k)
  dst[k]=dict(**m.stat(y),**m.delta(y,ref))
 stats[name]=dict(ref=m.stat(ref),arms=dst,late_counts=dict(changes))
 m.publish('partial-'+name+'.json',stats[name])
rr=resource.getrusage(resource.RUSAGE_SELF)
m.publish('complete.json',dict(outcome='COMPLETE',pools=stats,scope='mature H600 fixed ranking/NMS90+100, not RealHS Test1000',source_sha256=sha(Path(__file__)),native_cache_sha256=sha(bank),cpu_s=rr.ru_utime+rr.ru_stime,wall_s=time.monotonic()-t0,peak_rss_kib=rr.ru_maxrss,gpu_s=0))
