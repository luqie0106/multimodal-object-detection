"""Pinned original forwards only; no legacy pickle execution or fusion environment changes."""
from pathlib import Path
import sys,os,json,ast,types,inspect,hashlib,gzip,math,logging,resource,time,zipfile
import cv2,torch,torchvision,numpy as np
from torch import nn
import torch.nn.functional as F
from collections import OrderedDict
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-cft-llvip-1222'
PINS={'models/common.py':'bac9cf3ab2a4ba2b27328e13ae963c0b138639671c3f5cff3b68b8e588f72845','models/yolo_test.py':'e63d2b19f185470b1171ee3d22195a598a6dd7c05478fd86401caa80a97d693a','utils/general.py':'e65a4d9faebf7c2390bfa223843c87f0883005e880bd0e9a8a69a651fa946b0a','utils/datasets.py':'a563be22c7a6dbee727483a51a7ad34d1ae0714df41e16659dd3ec1e841ca991'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def dump(p,a):
 tmp=p.with_name(p.name+'.partial');v=json.dumps(a,allow_nan=False,separators=(',',':')).encode()
 with tmp.open('xb') as f:f.write(gzip.compress(v,1,mtime=0) if p.suffix=='.gz' else v);f.flush();os.fsync(f.fileno())
 assert not p.exists();tmp.replace(p)
def body(name,pick):
 p=D/'vendor'/name;assert sha(p)==PINS[name];blocks=[]
 for q in ast.parse(p.read_text()).body:
  if getattr(q,'name','') not in pick:continue
  if isinstance(q,ast.ClassDef):
   q.body=[a for a in q.body if isinstance(a,ast.Assign) or (isinstance(a,ast.FunctionDef) and a.name in ['forward','_make_grid','forward_once','fuseforward'])]
  blocks.append(q)
 assert {x.name for x in blocks}==set(pick)
 return compile(ast.Module(body=blocks,type_ignores=[]),str(p),'exec')
def modules():
 # Replicate precisely the archived model's path, admitting only the published layer class definitions.
 ns=dict(torch=torch,nn=nn,F=F,np=np,time=time,cv2=cv2,math=math,torchvision=torchvision)
 def mk(name):m=types.ModuleType(name);m.__dict__.update(ns);sys.modules[name]=m;return m
 mk('models');c=mk('models.common');y=mk('models.yolo_test')
 sel='Add Add2 Bottleneck C3 Concat Conv Focus GPT SPP SelfAttention myTransformerBlock'.split()
 exec(body('models/common.py',sel),c.__dict__);exec(body('models/yolo_test.py',['Detect','Model']),y.__dict__)
 a=mk('cft_evaluation');exec(body('utils/general.py',['xywh2xyxy','non_max_suppression']),a.__dict__);exec(body('utils/datasets.py',['letterbox']),a.__dict__)
 # Old pickle calls this TransformerBlock; model-state witness below distinguishes the self-attention+MLP block from the unrelated vision transformer also named TransformerBlock.
 safe=[getattr(c,x) for x in sel if x!='myTransformerBlock']+[(c.myTransformerBlock,'models.common.TransformerBlock'),y.Detect,y.Model]
 safe += [getattr(nn,x) for x in 'SiLU BatchNorm2d ModuleList Sequential Conv2d Dropout Linear LayerNorm AdaptiveAvgPool2d MaxPool2d Upsample'.split()]
 safe += [set,np.ndarray,np.dtype,(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),*{type(np.dtype(d)) for d in ('float64','float32','int64','int32','uint8')}]
 return a,c,y,safe
def load():
 a,c,y,safe=modules();p=D/'cft-llvip.pt';assert p.stat().st_size==413453231
 with zipfile.ZipFile(p) as f:assert f.testzip() is None
 with torch.serialization.safe_globals(safe): ck=torch.load(p,map_location='cpu',weights_only=True)
 net=ck.get('ema') or ck['model'];del ck;net.float().eval();ns=net.names;assert list(ns.values() if isinstance(ns,dict) else ns)==['person'],ns
 blocks=[m for m in net.modules() if isinstance(m,c.myTransformerBlock)];assert len(blocks)>0 and all({'ln_input','ln_output','sa','mlp'}==set(m._modules) for m in blocks)
 nets=[m for m in net.modules() if isinstance(m,c.GPT)];assert len(nets)==3 and all(isinstance(z.trans_blocks[0],c.myTransformerBlock) for z in nets)
 assert net.model[-1].nc==1 and any(m.f==-4 for m in net.model) and list(map(int,net.model[-1].stride))==[8,16,32]
 return net,a,{'source_sha256':sha(p),'state_tensors':len(net.state_dict()),'parameters':sum(q.numel() for q in net.parameters()),'crossmodality_layers':len(nets),'attention_blocks':len(blocks),'names':ns}
def main():
 assert Path.cwd()==R and not os.environ['CUDA_VISIBLE_DEVICES'];torch.set_num_threads(1);cv2.setNumThreads(1);t=time.monotonic();net,a,met=load();print('load',met,flush=True)
 ro=json.loads((D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes());sg=ro['scenes'];unique={}
 for im in sorted(ro['images'],key=lambda z:hashlib.sha256(('46|'+z['file_name']).encode()).digest()):unique.setdefault(str(sg[Path(im['file_name']).stem]),im)
 dm=D/'B';dm.mkdir(exist_ok=True);hds={};sides=[]
 with torch.inference_mode():
  for idx,im in enumerate(list(unique.values())[:32]):
   name=im['file_name'];s=Path(name).stem;p=dm/(s+'.json.gz');h,w=im['height'],im['width']
   if not p.exists():
    pix=[cv2.imread(str(R/'datasets/Train2000'/k/name),cv2.IMREAD_COLOR) for k in ['visible','infrared']];assert all(z.shape==(h,w,3) and z.dtype==np.uint8 for z in pix)
    x,infra=pix;gr=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY);ir=cv2.cvtColor(infra,cv2.COLOR_BGR2GRAY);raws={};times={}
    # Same fixed RGB and pixel grid in all three arms; shared letterbox (1024 long edge, minimal multiple of stride 32).
    def inp(v):
     if v.ndim==2:v=cv2.cvtColor(v,cv2.COLOR_GRAY2BGR)
     b,r,pad=a.letterbox(v,new_shape=(1024,1024),auto=True,stride=32);return torch.from_numpy(np.ascontiguousarray(b[:,:,::-1].transpose(2,0,1)))[None].float().div_(255),r,pad
    xt,scale,pad=inp(x)
    for k,v in [('T',ir),('S',np.roll(ir,w//2,axis=1)),('R',gr)]:
     it,r,pd=inp(v);assert r==scale and pd==pad;tb=time.monotonic();out,levels=net(xt,it)
     assert len(levels)==3 and out.shape[0]==1 and out.shape[2]==6 and torch.isfinite(out).all()
     yy=a.non_max_suppression(out.clone(),.001,.6,multi_label=True)[0];rr=[]
     for x0,y0,x1,y1,sc,c in yy.tolist():
      assert int(c)==0;x0,x1=np.clip((np.array([x0,x1])-pad[0])/scale[0],0,w);y0,y1=np.clip((np.array([y0,y1])-pad[1])/scale[1],0,h)
      if x1>x0 and y1>y0:rr.append([0,(x0+x1)/(2*w),(y0+y1)/(2*h),(x1-x0)/w,(y1-y0)/h,sc])
     raws[k]=rr;times[k]=round(time.monotonic()-tb,3)
    low=cv2.resize(ir,(256,144),interpolation=cv2.INTER_AREA).astype('f');lg=cv2.resize(gr,(256,144),interpolation=cv2.INTER_AREA).astype('f')
    edge=lambda t:cv2.magnitude(cv2.Sobel(t,-1,1,0),cv2.Sobel(t,-1,0,1))
    shift,rsp=cv2.phaseCorrelate(edge(low),edge(lg),cv2.createHanningWindow((256,144),cv2.CV_32F));assert np.isfinite([*shift,rsp]).all()
    ys,xs=np.nonzero(ir>8);assert len(xs)>0
    dump(p,{'stem':s,'size':[w,h],'IR_gt8_frame_fraction':round(len(xs)/(h*w),6),'IR_gt8_extents_fraction':[xs.min()/w,ys.min()/h,(xs.max()+1)/w,(ys.max()+1)/h],'IR_channel_max_spread':int(np.ptp(infra,axis=2).max()),'native_anchor_rows':int(out.shape[1]),'rows':raws,'time':times,'zero_IR':float((ir==0).mean()),'diag_grad_phase_xy_fraction_response':[shift[0]/256,shift[1]/144,rsp],'source_bytes':[sha(R/'datasets/Train2000'/v/name) for v in ['visible','infrared']]})
   hds[s]=sha(p)
   if idx==0 or (idx+1)%8==0:print(idx+1,s,flush=True)
 dump(D/'before-labels.json',{'B_labels_read':False,'images':32,'shards':hds,'source':met,'wall':time.monotonic()-t,'cpu':time.process_time(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
if __name__=='__main__':main()
