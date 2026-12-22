"""Native official PaddleDetection modules; registration namespace trims import of unrelated features. No operator or layer substituted."""
import json,os,types,sys,pickle,zipfile,hashlib,gzip,time,resource,warnings
from pathlib import Path
from acquire import D,P,digest
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python'
R=Path.home()/'projects/mmd';assert Path.cwd()==R
V=Path('/tmp/mmd-visdrone-cpu-v1');sys.path.insert(0,str(V))
import paddle, numpy as np, cv2
assert paddle.__version__=='2.6.2' and np.__version__=='1.26.4' and not paddle.is_compiled_with_cuda()
paddle.set_device('cpu');cv2.setNumThreads(1)
# Root init would eagerly register all training losses, trainers, metrics and unrelated architectures.
for n in ('ppdet','ppdet.core','ppdet.core.config','ppdet.modeling','ppdet.modeling.assigners','ppdet.modeling.losses','ppdet.modeling.backbones','ppdet.modeling.necks','ppdet.modeling.heads'):
 m=types.ModuleType(n);m.__path__=[str(D/'official'/n.replace('.','/'))];sys.modules[n]=m
from ppdet.modeling.losses.iou_loss import GIoULoss
sys.modules['ppdet.modeling.losses'].GIoULoss=GIoULoss
from ppdet.modeling.backbones.cspresnet import CSPResNet
from ppdet.modeling.necks.custom_pan import CustomCSPPAN
from ppdet.modeling.heads.ppyoloe_head import PPYOLOEHead
MODELS={'V':('ppyoloe_crn_s_80e_visdrone.pdparams','f5f314dfbafa8bdb46fc448254900c7f8c6011352309a48a3555affa26239a0d',10,{0:0,1:0,2:5,3:6,6:11}),'C':('ppyoloe_crn_s_300e_coco.pdparams','9d1e461db53f6ae135f79bed1bb4c1d2ba2f86b4914ddef03f127e4ff650e5cb',80,{0:0,1:5,2:6})}
def make(k):
 nm,h,n,mp=MODELS[k];assert digest(P/nm)==h
 d=pickle.load((P/nm).open('rb'),encoding='latin1')
 class Native(paddle.nn.Layer):
  def __init__(self):
   super().__init__()
   self.backbone=CSPResNet(use_large_stem=True,width_mult=.5,depth_mult=.33)
   self.neck=CustomCSPPAN(in_channels=[v.channels for v in self.backbone.out_shape],out_channels=[768,384,192],block_num=3,act='swish',spp=True,width_mult=.5,depth_mult=.33)
   self.yolo_head=PPYOLOEHead(in_channels=[v.channels for v in self.neck.out_shape],num_classes=n,exclude_nms=True,eval_size=[640,640])
  def forward(self,x):
   f=self.backbone({'image':x});f=self.neck(f);q=self.yolo_head(f);b,s,_=self.yolo_head.post_process(q,paddle.ones([1,2]));return b[0],s[0]
 model=Native();seen=model.state_dict(); buffers={'yolo_head.anchor_points','yolo_head.stride_tensor'}
 extras=set(d)-set(seen);assert extras<=buffers|{'StructuredToParameterName@@'},extras
 missing=set(seen)-set(d);assert missing<=buffers,missing
 # Release/2.9 creates the fixed grid as ordinary tensor attributes, not learned state. Reproduce
 # its real loader behavior: saved learned tensors are loaded; orphaned auxiliary keys cannot
 # override the shared official 640 grid. Audit old COCO EMA-grid arithmetic drift separately.
 delta={}
 for key in buffers:
  if key in d:
   a=getattr(model.yolo_head,key.split('.')[-1]).numpy();b=d[key];assert a.shape==b.shape;delta[key]=float(np.abs(a-b).max())
 obj={key:d[key] if key in d else x.numpy() for key,x in seen.items()}
 model.set_state_dict(obj);assert all(np.array_equal(x.numpy(),obj[key]) for key,x in model.state_dict().items())
 model.eval();return model,{'state_count':len(seen),'source_tensors_loaded':len(seen)-len(missing),'regen_fixed_only':sorted(missing),'COCO_grid_delta_in_feature_cells':delta,'unregistered_saved_fields':sorted(extras),'weight_sha':h}

def select(B,S,mp):
 B=np.clip(B/640,0,1);ret=[]
 for c in set(mp.values()):
  ss=S[[i for i,x in mp.items() if x==c]].max(0)
  ii=np.argsort(-ss,kind='stable')[:1000];ii=ii[(ss[ii]>=.001)&(B[ii,2]>B[ii,0])&(B[ii,3]>B[ii,1])]
  while len(ii):
   i=ii[0];x1,y1,x2,y2=B[i].tolist();ret.append([int(c),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,float(ss[i])]);ii=ii[1:]
   xy=B[ii,:2];wh=B[ii,2:]-xy;inter=np.maximum(0,np.minimum(B[ii,2:],[x2,y2])-np.maximum(xy,[x1,y1])).prod(1);ii=ii[inter<=.70*((x2-x1)*(y2-y1)+wh.prod(1)-inter)]
 return sorted(ret,key=lambda r:(-r[-1],*r[:5]))[:300]
def save(p,q):
 b=json.dumps(q,separators=(',',':'),allow_nan=False).encode();b=gzip.compress(b,compresslevel=1,mtime=0) if p.suffix=='.gz' else b
 t=p.with_suffix('.pending');t.write_bytes(b);os.link(t,p);t.unlink()
def main():
 start=time.monotonic();q=json.loads((D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes());ig={}
 for im in sorted(q['images'],key=lambda z:hashlib.sha256(('46|'+z['file_name']).encode()).digest()):ig.setdefault(str(q['scenes'][Path(im['file_name']).stem]),im)
 ims=list(ig.values())[:96];models={};identity={};(D/'B').mkdir(exist_ok=True)
 for k in MODELS:models[k],identity[k]=make(k)
 if not (D/'inputs.json').exists():save(D/'inputs.json',{'models':identity,'roster':[im['id'] for im in ims],'labels_read':False,'src_module_keys':[k for k in sys.modules if k.startswith('ppdet')]})
 with paddle.no_grad():
  for idx,im in enumerate(ims[:1] if "--first" in sys.argv else ims):
   p=D/'B'/(str(im['id'])+'.json.gz')
   if not p.exists():
    img=cv2.imread(str(R/'datasets/Train2000/visible'/im['file_name']))
    assert list(img.shape[:2])==[im['height'],im['width']]
    x=cv2.cvtColor(cv2.resize(img,(640,640),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB).astype('float32')/255
    x=(x-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f');x=paddle.to_tensor(x.transpose(2,0,1)[None].copy());out={}
    for nm,model in models.items():
     b,s=model(x);B,S=b.numpy(),s.numpy();assert B.shape==(8400,4) and S.shape==(MODELS[nm][2],8400) and np.isfinite(B).all() and np.isfinite(S).all()
     if idx==0:
      o=D/(nm+'-first-raw.npz')
      if not o.exists():np.savez_compressed(o,boxes=B,scores=S)
     out[nm]=select(B,S,MODELS[nm][3])
     if nm=='V':out['VR']=select(B,S,{k:c for k,c in MODELS[nm][3].items() if c!=11})
    out['W']=[[r[0],1-r[1],*r[2:]] for r in out['V']];save(p,out)
   if idx==0 or (idx+1)%8==0:print(idx+1,'/96',round(time.monotonic()-start,2),flush=True)
 if '--first' in sys.argv:return
 assert (D/'independent-first.json').stat().st_size>0
 save(D/'before-labels.json',{'B':96,'B_labels_read':False,'b_shards':{str(im['id']):digest(D/'B'/(str(im['id'])+'.json.gz')) for im in ims},'model':identity,'t_mono':time.monotonic()-start,'cpu_s':time.process_time(),'rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'inputs_sha':digest(D/'inputs.json')})
if __name__=='__main__':main()
