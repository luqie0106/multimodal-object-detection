"""Production-only VP12 native normalized RGB predictions; no labels or training."""
import gzip,os,sys,time
from pathlib import Path
from sealed import ARM,ROOT,RUN,SOURCE,CONTRACTS,LIM,atomic,read,sha
DEV=ROOT/'runs/research/yoloe-vp12-20261217a'
# Hash-binding before importing the existing detector or local third-party implementation.
pins=read(SOURCE/'detector.json')
assert sha(DEV/'vp12.py')==pins['vp12_source']
assert sha(DEV/'providers.sha256')==pins['providers']
for line in (DEV/'providers.sha256').read_text().splitlines():
 h,p=line.split();assert sha(ROOT/p)==h,p
sys.path.insert(0,str(DEV))
from vp12 import S,CLASSES,boxes,convert,fold,item,load_checkpoint,restore
import cv2,numpy as np,torch

def producer(device):
 p=read(SOURCE/'detector.json')
 for name,h in [('result/Final10.pt',p['endpoint']),('yoloe-11l-seg.pt',p['checkpoint']),
                ('result/report.json',p['development_report']),('complete.json',p['experiment_complete'])]:
  assert sha(DEV/name)==h,name
 # Exclude any A/B assets from loading: the training-produced frozen tensor contains the original shared prototypes.
 src,_=load_checkpoint(DEV/'yoloe-11l-seg.pt',device='cpu',fuse=False)
 m,n,drop=convert(src)
 assert n==1108 and drop==62
 del src,_
 m=m.to(device)
 a=torch.load(DEV/'result/Final10.pt',map_location='cpu',weights_only=True)
 pe=a['prototypes']
 assert a['used_source']==p['checkpoint'] and a['steps']==3500 and a['epoch']==10 and list(pe.shape)==[1,12,512]
 assert a['counts'].tolist()==[378,22,271,141,135,65,149,31,143,87,49,6]
 assert torch.isfinite(pe).all() and torch.allclose(pe.norm(dim=-1),torch.ones(1,12),atol=1e-5)
 if ARM=='V0':fold(m,pe.to(device))
 else: m=restore(m,a)
 return m.eval().requires_grad_(False),p

@torch.inference_mode()
def predict(m,img,device):
 x,_,meta=item(img,[],S)
 raw=m(x.to(device)[None].float()/255)[0]
 assert torch.isfinite(raw).all()
 return [[z.category,*z.xywh,z.confidence] for z in boxes(raw,meta)]

def smoke():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 m,p=producer('cpu')
 # Use trusted weights and actual real network with a label-free image geometry smoke.
 img=np.random.default_rng(20261217).integers(0,256,(160,240,3),dtype=np.uint8)
 y=predict(m,img,'cpu')
 assert len(CLASSES)==12 and len(y)<=300
 import hashlib
 atomic(RUN/'real-cpu.json',dict(arm=ARM,ok=True,checkpoint=p['checkpoint'],endpoint=p['endpoint'],
   output_rows=len(y),output_sha=hashlib.sha256(repr(y).encode()).hexdigest(),gpu_used=False,real_endpoint=True))

def export():
 assert read(RUN/'real-cpu.json')['ok'] and read(RUN/'real-cpu.json')['arm']==ARM
 assert read(RUN/'anchor_fusion.json')['original_s0_exact_images']==1000
 import fcntl
 fd=int(os.environ['MMD_GPU_LOCK_FD']); lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
 assert os.path.samestat(os.fstat(fd),os.stat(lock))
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 deadline=float(os.environ['K_STAGE_DEADLINE']); start=time.monotonic()
 gpu='cuda:0'; _,total=torch.cuda.mem_get_info()
 torch.cuda.set_per_process_memory_fraction(min(1.,LIM['reserved']/total))
 m,p=producer(gpu)
 ident=ROOT/'runs/data/mmd-test1000-identity/identity.json'
 dim=ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json'
 assert sha(ident)==CONTRACTS['identity_sha'] and sha(dim)==CONTRACTS['dimensions_sha']
 ids=read(ident); dims=read(dim)['dimensions']; names=ids['official_visible_ids']
 assert len(names)==len(set(names))==1000
 out=RUN/'native';out.mkdir(exist_ok=False); table={}
 loop=time.monotonic()
 for i,name in enumerate(names,1):
  assert Path(name).parts==('visible',Path(name).name),name
  q=ROOT/'datasets/Test1000'/name
  ref=ids['files'][name]; assert q.stat().st_size==ref['bytes'] and sha(q)==ref['sha256']
  img=cv2.imread(str(q),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
  stem=q.stem; assert stem not in table and list(img.shape[1::-1])==dims[stem]
  table[stem]=predict(m,img,gpu)
  assert torch.cuda.max_memory_reserved()<=LIM['reserved']
  if i==32:
   dt=time.monotonic()-loop
   assert dt*(1000-i)/i*1.25+6<deadline-time.monotonic(),'Predicted VP12 export exceeds GPU cap'
  if i%200==0:print(i,'native images',flush=True)
 assert set(table)==set(dims)
 path=out/'candidates.json.gz'
 with gzip.open(path,'xt') as f:__import__('json').dump(table,f,allow_nan=False)
 atomic(out/'report.json',dict(arm=ARM,checkpoint_sha256=p['checkpoint'],endpoint_sha256=p['endpoint'],
  candidate_sha256=sha(path),identity_sha256=sha(ident),dimensions_sha256=sha(dim),images=1000,
  rows=sum(map(len,table.values())),labels_read=False,wall_seconds=time.monotonic()-start,
  cuda_reserved=torch.cuda.max_memory_reserved(),exit_code=0))

if __name__=='__main__':{'smoke':smoke,'export':export}[sys.argv[1]]()
