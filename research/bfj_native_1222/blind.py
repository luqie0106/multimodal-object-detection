"""Independent CPU readout of original POS/BFJ networks. Each arm runs in its own process."""
import os,sys,hashlib,json,gzip,time,resource
from pathlib import Path
import numpy as np
import torch,cv2
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-bfj-native-1222'
assert R==Path.cwd() and os.getenv('CUDA_VISIBLE_DEVICES')==''
U=D/'upstream';sys.path[:0]=[str(U/'model/rcnn_fpn_baseline'),str(U/'lib')]
from utils.nms_utils import cpu_nms
torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
def sh(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def put(p,x):
 b=json.dumps(x,separators=(',',':'),allow_nan=False).encode();b=gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b
 t=p.with_suffix('.writing-'+str(os.getpid()))
 with t.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 assert not p.exists();os.replace(t,p)
def read(p):return json.loads(gzip.decompress(p.read_bytes()))
def main(k,verify=False):
 assert k in ('P','T');t=time.monotonic()
 if k=='T':from network_bfj import Network,config
 else:from network_pos import Network,config
 assert config.class_names[1:]==['person','face'] and config.test_nms_method=='normal_nms' and config.test_nms==.5 and config.pred_cls_threshold==.01
 wpath=D/'donor'/(k+'.pth');wsha=sh(wpath);assert (D/'donor'/(k+'.sha256')).read_text().split()[0]==wsha
 cp=torch.load(wpath,map_location='cpu',weights_only=True);sd=cp['state_dict'];del cp
 net=Network().eval();keys=len(sd);res=net.load_state_dict(sd,strict=True);assert not res.missing_keys and not res.unexpected_keys;del sd
 ro=json.loads((D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes());v={}
 for im in sorted(ro['images'],key=lambda z:hashlib.sha256(('46|'+z['file_name']).encode()).digest()):v.setdefault(str(ro['scenes'][Path(im['file_name']).stem]),im)
 images=list(v.values())[:96];dm=D/'B'/k;dm.mkdir(parents=True,exist_ok=True)
 def infer(im):
  fn=R/'datasets/Train2000/visible'/im['file_name'];a=cv2.imread(str(fn),cv2.IMREAD_COLOR);h,w=a.shape[:2];assert (w,h)==(im['width'],im['height'])
  scale=min(800/min(h,w),1400/max(h,w));hh,ww=round(h*scale),round(w*scale)
  inp=torch.from_numpy(cv2.resize(a,(ww,hh),interpolation=cv2.INTER_LINEAR).transpose(2,0,1).copy()).float()[None];info=torch.tensor([[hh,ww,scale,h,w,0]],dtype=torch.float32)
  with torch.inference_mode():out=net(inp,info)
  tab=out[0].numpy().astype(np.float32,copy=False);assert out[-1]==2 and tab.ndim==2 and tab.shape[1]==(8 if k=='T' else 6) and len(tab)>0 and np.isfinite(tab).all()
  cidx=tab.shape[1]-2;keep=tab[(tab[:,-1]==1)&(tab[:,cidx]>.01)];kept=keep[cpu_nms(keep,.5)] if len(keep) else keep
  boxes=kept[:,:4]/np.float32(scale);boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,w);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,h)
  rows=[]
  for b,sc in zip(boxes.astype(float),kept[:,cidx]):
   x,y,xx,yy=b
   if xx>x and yy>y:rows.append([0,(x+xx)/2/w,(y+yy)/2/h,(xx-x)/w,(yy-y)/h,float(sc)])
  return dict(stem=Path(im['file_name']).stem,rows=rows,raw=len(tab),pre_nms=len(keep),source_sha=sh(fn),weight_sha=wsha,network_state_tensors=keys)
 hashes={}
 if verify:
  im=images[0];name=Path(im['file_name']).stem;prev=read(dm/(name+'.json.gz'));new=infer(im);assert new==prev
  f=D/('readback-'+k+'.json')
  if not f.exists():put(f,dict(official_state_tensors=keys,weight_sha=wsha,native_first_image_equal=True,independent_PID=os.getpid(),native_person_rows=len(prev['rows']),B_labels_read=False))
  return
 for i,im in enumerate(images):
  s=Path(im['file_name']).stem;p=dm/(s+'.json.gz')
  if not p.exists():put(p,infer(im))
  z=read(p);assert z['stem']==s and z['weight_sha']==wsha and z['network_state_tensors']==keys
  if i==0:assert z==infer(im)
  hashes[s]=sh(p)
  if i%16==0:print(k,i+1,len(z['rows']),time.monotonic()-t,flush=True)
 out=D/('before-'+k+'.json')
 if not out.exists():put(out,dict(B_labels_read=False,shards=hashes,weight_sha=wsha,tensors=keys,independent_first_image_checked=False,repeated_first_image_exact=True,wall=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':main(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=="verify")
