"""R5-exclusive officially trained 12-class RepPoints 2100, frozen moment geometry/old weights; zero training."""
import os,json,gzip,hashlib,sys,time,math,ast,subprocess
from pathlib import Path
H=Path.home(); ROOT=H/'projects/mmd'; PY=H/'miniconda3/envs/fusion/bin/python'; D=H/'.local/share/mmd-q-ssd-20261221/dot-rp9-lineage-1222'; OUT=D/'official'
ID='dot62-reppoints-2100-native-20261222-h600'; END='RP9_2100_OFFICIAL_BLIND_H600'
HOLD='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'; TRAIN='096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9'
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
SRC=ROOT/'runs/research/rp9-b700-20261217a-recovery'
def inputs():
 ax=names('multimodal_val_30.txt',HOLD,600);assert not set(ax)&set(names('multimodal_train_70.txt',TRAIN,1400))
 q=read(D/'readback.json');assert q['outcome']=='B700_ARRAYS_PASS_CPU_NOT_BIT_EQUIVALENT' and q['probe_sha']==sha(D/'probe.json') and q['audit_sha']==sha(D/'audit.json')
 return ax,read(D/'probe.json')
def validate(ax,r):
 bank={};sig={}
 for i in range(0,600,20):
  p=OUT/f'{i:03}.json.gz';z=read(p);assert z['head']==r['class_head_sha'] and z['base']==r['weight_sha'] and z['manifest']==HOLD
  assert list(z['bank'])==[Path(n).stem for n in ax[i:i+20]]
  for k,rows in z['bank'].items():assert len(rows)<=100 and all(len(v)==6 and isinstance(v[0],int) and 0<=v[0]<12 and all(math.isfinite(a) for a in v) and v[3]>0 and v[4]>0 and 0.05<=v[5]<=1 for v in rows)
  bank.update(z['bank']);sig[p.name]=sha(p)
 assert len(bank)==600;pub(OUT/'RP.json.gz',bank)
 return dict(outcome=END,source=SRC.name,images=600,rows=sum(map(len,bank.values())),classes=r['class_names'],head=r['class_head_sha'],base=r['weight_sha'],scope='zero further training, A700 fitted class tower, frozen RP9 geometry',chunks=sig,native_sha256={'RP':sha(OUT/'RP.json.gz')},labels_read=False,training=False)
def main():
 ax,r=inputs()
 if sys.argv[1:]==['verify']:
  assert os.environ['CUDA_VISIBLE_DEVICES']=='';pub(OUT/'independent-native.json',validate(ax,r));return
 guard();start=time.monotonic()
 import torch,cv2
 sys.path.insert(0,str(SRC));import rp9 as RP
 assert sha(SRC/'rp9.py')==r['implementation'] and sha(SRC/'adapt_cls.pth')==r['class_head_sha'];assert '5050' in torch.cuda.get_device_properties(0).name
 torch.manual_seed(RP.SEED);torch.set_num_threads(1);cv2.setNumThreads(1)
 m=RP.Model(RP.inventory(),'cuda',adapt=True).eval();w=torch.load(SRC/'adapt_cls.pth',map_location='cuda',weights_only=True);m.learn.load_state_dict(w,strict=True)
 assert len(w)==r['learned_tensors'] and all(torch.equal(m.learn[k],v) for k,v in w.items());del w
 # Same-device matched witness distinguishes CPU/NMS drift from changed donor/implementation.
 # Precede any H600 work with fixed historical 4 B700 images, read no labels/production.
 import gzip as gz
 from PIL import Image
 probe=[]
 with gz.open(SRC/'native.jsonl.gz','rt') as f0:
  for i,ln in enumerate(f0):
   if i==4:break
   stem,rr,keep=json.loads(ln);meta=next(z for z in json.loads((D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes())['images'] if Path(z['file_name']).stem==stem)
   w=meta['width'];h=meta['height'];im=ROOT/'datasets/Train2000/visible'/meta['file_name'];x,_,sh=RP.sample((stem,im,w,h,[]));cur=RP.export(m,x.to('cuda'),sh);ids={j['query']:j for j in rr};prior=[ids[k] for k in keep]
   sys.path.insert(0,str(ROOT));from e05_competition_eval import iou
   # Match one-to-one class/close geometry, tolerate normal backend roundoff but not replacement candidates.
   used=set();ious=[];score_diff=[]
   for a in prior:
    cands=[j for j,g in enumerate(cur) if j not in used and g['cls']==a['cls']]
    j=max(cands,key=lambda j:iou(a['xyxy'],cur[j]['xyxy']),default=None);best=iou(a['xyxy'],cur[j]['xyxy']) if j is not None else 0.
    if j is not None:used.add(j);score_diff.append(abs(cur[j]['score']-a['score']))
    ious.append(best)
   probe.append(dict(stem=stem,old=len(prior),new=len(cur),min_iou=min(ious),max_score_diff=max(score_diff),matching_95=sum(v>=.95 for v in ious)))
 OUT.mkdir(exist_ok=True);pub(OUT/'cuda-witness.json',probe)
 if not all(t['old']==t['new']==t['matching_95'] and t['max_score_diff']<.003 for t in probe):raise RuntimeError('archived CUDA witness changed: leave H600 unrun')
 from PIL import Image
 OUT.mkdir(exist_ok=True);tick=time.monotonic();num=0
 for i in range(0,600,20):
  if os.getenv('MMD_PAUSE_FILE') and Path(os.environ['MMD_PAUSE_FILE']).exists():return 75
  p=OUT/f'{i:03}.json.gz';xs=ax[i:i+20]
  if p.exists():
   z=read(p);assert list(z['bank'])==[Path(v).stem for v in xs] and z['head']==r['class_head_sha'] and z['base']==r['weight_sha'] and z['manifest']==HOLD;continue
  b={}
  for n in xs:
   f=ROOT/'datasets/Train2000/visible'/n
   with Image.open(f) as im:w,h=im.size
   x,_,sh=RP.sample((Path(n).stem,f,w,h,[]));rs=RP.export(m,x.to('cuda'),sh);ss=[]
   for z in rs:
    a,y,c,d=z['xyxy'];ss.append([z['cls'],(a+c)/(2*w),(y+d)/(2*h),(c-a)/w,(d-y)/h,z['score']])
   b[Path(n).stem]=ss
  torch.cuda.synchronize();pub(p,dict(bank=b,head=r['class_head_sha'],base=r['weight_sha'],manifest=HOLD));num+=20;elapsed=time.monotonic()-tick;mem=torch.cuda.max_memory_reserved()
  print(json.dumps(dict(images=i+20,eta_s=(580-i)*elapsed/num,reserved=mem)),flush=True);assert mem<=7.6*2**30 and (num!=20 or elapsed/20*600<1800)
 subprocess.run([str(PY),'-B',__file__,'verify'],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
 q=read(OUT/'independent-native.json');q.update(wall_s=time.monotonic()-start,peak_reserved=torch.cuda.max_memory_reserved(),native_readback_sha256=sha(OUT/'independent-native.json'));pub(OUT/'h600-complete.json',q)
if __name__=='__main__':sys.exit(main())
