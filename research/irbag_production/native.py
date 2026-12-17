"""Use the frozen IR-Bag trained bridge and paired FP32 transform, no labels or training."""
import fcntl,gzip,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
from sealed import ARM,ROOT,RUN,SOURCE,CONTRACTS,LIM,atomic,read,sha

p=read(SOURCE/'detector.json')
DEV=ROOT/'runs/research/ir-bag-20261217a'
REG=ROOT/'runs/research/reg-ir8-20261217a/src'
ENGINE=DEV/'T-h600/source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035'
ROUTE=ROOT/'tools/route2_frozen'

def producer(device):
 for k,v in p['files'].items():assert sha(DEV/k)==v,k
 for k,v in p['providers'].items():assert sha(ROOT/k)==v,k
 assert read(DEV/'complete.json')['outcome']=='COMPLETE'
 original=ROOT/'runs/ops/r38-round8-production/cache/C3-Test1000/report.json'
 assert sha(original)==p['original_c3_report']
 assert read(original)['checkpoint_sha256']==p['checkpoint']
 assert read(original)['test_identity_sha256']==CONTRACTS['identity_sha']
 sys.path[:0]=[str(DEV/'src'),str(REG),str(ROOT)]
 from research.irbag.inputs import DEPS,BIND
 for name,h in DEPS.items(): assert sha(Path(importlib.util.find_spec(name).origin))==h,name
 from research import rpsb_detect_admission as parent
 assert sha(ROOT/parent.CONFIG_REL)==BIND[str(parent.CONFIG_REL)]
 manifest=read(DEV/'src/deployment-manifest.json')
 for f,h in manifest['files'].items():assert sha(DEV/'src'/f)==h,f
 # Reuse the previously staged, hash-bound source tree and evaluator import shim.
 sys.path[:0]=[str(ROUTE),str(ENGINE)]
 from research.rpsb.preflight import install_unused_evaluator_alias
 install_unused_evaluator_alias(RUN)
 import torch,torchvision
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from engine.data.transforms import Compose
 import deimv2_rgbir_model
 if torchvision.__version__.split('+')[0]=='0.22.1':
  import r12_deim_transforms
  r12_deim_transforms.install()
 from research.irbag.run import emit_post, setup
 from r7_rtdetr import candidate_box
 net,cfg=setup(ROOT,ARM,device)
 trained=read(DEV/ARM/'trained.json')
 ck=torch.load(DEV/ARM/'bridge-ema.pth',map_location='cpu',weights_only=True)
 assert (ck['arm'],ck['updates'],ck['mother'])==(ARM,1400,p['checkpoint'])
 assert trained['ok'] and trained['updates']==1400 and trained['checkpoint_sha256']==p['files'][f'{ARM}/bridge-ema.pth']
 net.bridge.load_state_dict(ck['module'],strict=True)
 post=cfg.postprocessor
 assert post.num_classes==12 and post.num_top_queries==300 and not post.deploy_mode and post.use_focal_loss
 ops=[o for o in cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops'] if o['type']!='Normalize']+[{'type':'StackIR'}]
 assert [o['type'] for o in ops]==['Resize','ConvertPILImage','StackIR']
 return torch,net.eval(),cfg,Compose(ops,policy=None),emit_post,candidate_box

def predict(bundle,im,ir,device):
 torch,net,cfg,tf,emit,candidate=bundle
 w,h=im.size
 assert ir.size==(w,h)
 z,_,_=tf(im,dict(ir=ir),None)
 x=z.as_subclass(torch.Tensor).unsqueeze(0).to(device)
 assert tuple(x.shape)==(1,6,1024,1024) and x.dtype==torch.float32
 with torch.inference_mode(): return emit(net,cfg,x[:,:3],x[:,3:],h,w,candidate)

def smoke():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 from PIL import Image
 import numpy as np
 rng=np.random.default_rng(20261217)
 ims=[Image.fromarray(rng.integers(0,256,(160,240,3),dtype=np.uint8)) for _ in range(2)]
 y=predict(producer('cpu'),*ims,'cpu')
 assert 0<len(y)<=300
 atomic(RUN/'real-cpu.json',dict(arm=ARM,ok=True,checkpoint=p['checkpoint'],endpoint=p['files'][f'{ARM}/bridge-ema.pth'],
  output_rows=len(y),output_sha=hashlib.sha256(repr(y).encode()).hexdigest(),gpu_used=False,real_endpoint=True))

def export():
 assert read(RUN/'real-cpu.json')['ok'] and read(RUN/'real-cpu.json')['arm']==ARM
 assert read(RUN/'anchor_fusion.json')['original_s0_exact_images']==1000
 lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock';fd=int(os.environ['MMD_GPU_LOCK_FD'])
 assert os.path.samestat(os.fstat(fd),os.stat(lock));fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 deadline=float(os.environ['K_STAGE_DEADLINE']);start=time.monotonic()
 import torch
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False
 _,total=torch.cuda.mem_get_info()
 torch.cuda.set_per_process_memory_fraction(min(1.,LIM['reserved']/total))
 b=producer('cuda')
 from PIL import Image
 ident=ROOT/'runs/data/mmd-test1000-identity/identity.json'
 dim=ROOT/'runs/production/full-inference-20261213a/ECDetFull/report.json'
 assert sha(ident)==CONTRACTS['identity_sha'] and sha(dim)==CONTRACTS['dimensions_sha']
 ids=read(ident);dims=read(dim)['dimensions'];names=ids['official_visible_ids']
 assert len(names)==len(set(names))==1000
 out=RUN/'native';out.mkdir(exist_ok=False);table={};loop=time.monotonic()
 for i,name in enumerate(names,1):
  assert Path(name).parts==('visible',Path(name).name)
  inputs=[];stem=Path(name).stem
  for rel in (name,'infrared/'+Path(name).name):
   path=ROOT/'datasets/Test1000'/rel
   ref=ids['files'][rel];assert path.stat().st_size==ref['bytes'] and sha(path)==ref['sha256']
   with Image.open(path) as im:
    assert list(im.size)==dims[stem]
    inputs.append(im.convert('RGB'))
  assert stem not in table
  table[stem]=predict(b,*inputs,'cuda')
  assert torch.cuda.max_memory_reserved()<=LIM['reserved']
  if i==32:
   elapsed=time.monotonic()-loop;left=deadline-time.monotonic();proj=elapsed*968/32*1.10+8
   atomic(RUN/'native_admission.json',dict(images=i,elapsed_s=elapsed,remaining_s=left,projected_s=proj,passed=proj<left))
   assert proj<left,'Predicted native export beyond cap'
  if i%100==0:print(i,'native images',flush=True)
 assert set(table)==set(dims)
 candidate=out/'candidates.json.gz'
 with gzip.open(candidate,'xt') as f:json.dump(table,f,allow_nan=False)
 atomic(out/'report.json',dict(arm=ARM,checkpoint_sha256=p['checkpoint'],endpoint_sha256=p['files'][f'{ARM}/bridge-ema.pth'],
  candidate_sha256=sha(candidate),identity_sha256=sha(ident),dimensions_sha256=sha(dim),images=1000,
  rows=sum(map(len,table.values())),modalities=['visible','infrared'],labels_read=False,wall_seconds=time.monotonic()-start,
  cuda_reserved=torch.cuda.max_memory_reserved(),exit_code=0))

if __name__=='__main__':{'smoke':smoke,'export':export}[sys.argv[1]]()
