"""R5-exclusive checkpointed matched 640 single-view O365v1/COCO; never reads evaluation labels."""
import os,json,gzip,hashlib,sys,time,math,ast,subprocess
from pathlib import Path
H=Path.home(); ROOT=H/'projects/mmd'; PY=H/'miniconda3/envs/fusion/bin/python'; D=H/'.local/share/mmd-q-ssd-20261221/dot-objects365-native-1222'; OUT=D/'official'
ID='dot62-objects365-native-pair-20261222-h600'; END='O365_COCO_OFFICIAL_BLIND_H600'
HOLD='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'; TRAIN='096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9'
FP={'O':D/'weights/yolo26m-objv1-150.pt','C':ROOT/'runs/research/astra-round7-yolo26-ml-p2-paired-smoke-20261220a/donors/yolo26m.pt'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def pub(p,d):
 b=json.dumps(d,separators=(',',':'),allow_nan=False).encode();b=gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b
 if p.exists():assert read(p)==d;return
 q=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
 with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 assert not p.exists();q.replace(p)
def names(f,h,n):
 p=ROOT/'.e02-split'/f;assert sha(p)==h
 src=[x.strip().replace(chr(92),'/') for x in p.read_text('utf-8-sig').splitlines() if x.strip()]
 assert all('/datasets/Train2000/visible/' in x for x in src);out=[Path(x).name for x in src];assert n==len(out)==len(set(Path(y).stem for y in out));return out
def guard():
 assert Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent and Path.cwd()==ROOT and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
 assert 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text()
 fd=int(os.environ['MMD_GPU_LOCK_FD']);token=os.environ['MMD_QUEUE_RUN_TOKEN']; assert token and os.path.samefile('/proc/self/fd/'+str(fd),ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock')
 assert any('FLOCK' in s and 'WRITE' in s for s in Path('/proc/self/fdinfo/'+str(fd)).read_text().splitlines())
 for i in range(50):
  state=read(ROOT/'runs/ops/training-queue/state.json');f=state.get('release_fence') or {};r=[t for t in state['tasks'] if t['spec']['id']==ID and t['status']=='running']
  if len(r)==1 and f.get('id')==ID and f.get('gpu') and f.get('token')==token==r[0].get('run_token') and r[0]['spec']['authorized'] is True and r[0].get('pid')==os.getpid()==f.get('pgid'):return
  time.sleep(.1)
 raise RuntimeError('missing exclusive lease')
def inputs():
 axis=names('multimodal_val_30.txt',HOLD,600); assert not set(axis)&set(names('multimodal_train_70.txt',TRAIN,1400))
 c=read(D/'before-labels.json');assert c['labels_read'] is False and c['images']==700 and len(c['shards'])==70
 assert sha(D/'before-labels.json')==read(D/'readback.json')['blind_manifest']=='723597ec21e683d603ac9e6aabb727ed596dc023c45379c8e1aa5072ae6d0f7f'
 assert c['models']=={'O':'e16bb4be917b36071d2b6bccb348887db0f3141fc837a3ee945256100fad9065','C':'401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'}
 return axis,c
def readback(axis,c):
 b={k:{} for k in ('O','C','OR')};chunks={}
 for i in range(0,600,20):
  p=OUT/f'{i:03}.json.gz';g=read(p);assert g['h']==HOLD and g['models']==c['models']
  for a in ('O','C'):
   assert list(g[a])==[Path(v).stem for v in axis[i:i+20]]
   for s,v in g[a].items():
    assert len(v)<=300 and all(len(z)==7 and c['mapping'][a][str(z[6])]==z[0] and all(math.isfinite(j) for j in z) and 0<z[3]<=1.00001 and 0<z[4]<=1.00001 and .000999<=z[5]<=1 for z in v)
    b[a][s]=[z[:6] for z in v]
    if a=='O':b['OR'][s]=[z[:6] for z in v if z[0] not in (8,9,11)]
  chunks[p.name]=sha(p)
 for k in b:pub(OUT/(k+'.json.gz'),b[k])
 return dict(images=600,outcome=END,chunks=chunks,manifest_sha256=HOLD,weight_sha256=c['models'],native_sha256={k:sha(OUT/(k+'.json.gz')) for k in b},rows={k:sum(map(len,b[k].values())) for k in b},labels_read=False,training=False)
def main():
 axis,c=inputs()
 if sys.argv[1:]==['verify']:
  pub(OUT/'independent-native.json',readback(axis,c));return
 guard();start=time.monotonic();sys.path.insert(0,str(ROOT))
 import cv2,torch
 from ultralytics import YOLO
 torch.set_num_threads(1);cv2.setNumThreads(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_properties(0).name
 aliases=next(ast.literal_eval(n.value) for n in ast.parse((D/'blind.py').read_text()).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='ALIASES');ids={s:j for j,ls in enumerate(aliases) for s in ls}
 m={};
 for a,p in FP.items():
  assert sha(p)==c['models'][a];m[a]=YOLO(p);assert {str(k):ids[v] for k,v in m[a].names.items() if v in ids}==c['mapping'][a]
 OUT.mkdir(exist_ok=True);t=time.monotonic();made=0
 for i in range(0,600,20):
  if os.getenv('MMD_PAUSE_FILE') and Path(os.environ['MMD_PAUSE_FILE']).exists():return 75
  p=OUT/f'{i:03}.json.gz';rows=axis[i:i+20]
  if p.exists():
   z=read(p);assert z['h']==HOLD and z['models']==c['models'] and all(list(z[a])==[Path(v).stem for v in rows] for a in m);continue
  g={'h':HOLD,'models':c['models'],'O':{},'C':{}}
  for j in range(0,20,2):
   imgs=[cv2.imread(str(ROOT/'datasets/Train2000/visible'/s)) for s in rows[j:j+2]];assert all(v is not None for v in imgs)
   for a,model in m.items():
    out=model.predict(imgs,device=0,imgsz=640,conf=.001,max_det=300,batch=2,half=False,rect=False,verbose=False,save=False)
    for rr,name in zip(out,rows[j:j+2]):
     b=rr.boxes;g[a][Path(name).stem]=[[c['mapping'][a][str(int(k))],*v,float(sc),int(k)] for v,k,sc in zip(b.xywhn.cpu().tolist(),b.cls.cpu().tolist(),b.conf.cpu().tolist()) if str(int(k)) in c['mapping'][a] and min(v[2:])>0]
  torch.cuda.synchronize();pub(p,g);made+=20;elapsed=time.monotonic()-t;mem=torch.cuda.max_memory_reserved()
  print(json.dumps(dict(images=i+20,of=600,actual_s=elapsed,eta_s=(580-i)*elapsed/made,peak_reserved=mem)),flush=True)
  assert mem<=7.6*2**30 and (made!=20 or elapsed/20*600<1800),'short-screen cost or memory deviates; saved prior candidate chunks'
 # True separate reader, no CUDA and no model load.
 subprocess.run([str(PY),'-B',__file__,'verify'],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
 q=read(OUT/'independent-native.json');q.update(wall_s=time.monotonic()-start,peak_reserved=torch.cuda.max_memory_reserved(),native_readback_sha256=sha(OUT/'independent-native.json'));pub(OUT/'h600-complete.json',q)
if __name__=='__main__':sys.exit(main())
