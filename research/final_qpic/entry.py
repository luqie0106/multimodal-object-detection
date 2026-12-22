import os,sys,hashlib,json,gzip,types,time,tempfile,shutil
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from PIL import Image
import torch,torchvision
from torchvision.transforms import functional as TF
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'dot-qpic-final-1222';sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import load,save,sha,cmod
MAP={0:0,1:5,2:6,8:1,**{k:2 for k in range(14,24)},32:7,56:3}
def roster():return load(V/'dot-pose-final-1222/roster-B.json')
def build(dev):
 U=D/'donor/upstream';view=D/'source-view'
 if not view.is_dir():
  nv=Path(tempfile.mkdtemp(prefix='qpic-src-',dir=D))
  for k in ('models','util'):shutil.copytree(U/k,nv/k)
  p=nv/'util/misc.py';src=p.read_text();k="float(torchvision.__version__[:3]) < 0.7";assert k in src;src=src.replace(k,"tuple(map(int,torchvision.__version__.split('+')[0].split('.')[:2])) < (0,7)");p.write_text(src)
  p=nv/'models/backbone.py';src=p.read_text();assert src.count('pretrained=is_main_process()')==1;p.write_text(src.replace('pretrained=is_main_process()','pretrained=False'));nv.rename(view)
 sys.path.insert(0,str(view))
 # Avoid importing unused DETR segmentation dependencies via the upstream training dispatcher.
 mdl=types.ModuleType('models');mdl.__path__=[str(view/'models')];sys.modules['models']=mdl
 from models.hoi import DETRHOI,PostProcessHOI
 from models.backbone import build_backbone
 from models.transformer import build_transformer
 a=types.SimpleNamespace(hidden_dim=256,position_embedding='sine',lr_backbone=1e-5,masks=False,backbone='resnet50',dilation=False,dropout=.1,nheads=8,dim_feedforward=2048,enc_layers=6,dec_layers=6,pre_norm=False)
 m=DETRHOI(build_backbone(a),build_transformer(a),80,117,100,False).eval();p=D/'donor/qpic_resnet50_hico.pth';assert p.stat().st_size==499036047
 import argparse
 with torch.serialization.safe_globals([argparse.Namespace]):
  ck=torch.load(p,map_location='cpu',weights_only=True)
 sd=ck['model'];assert set(sd)==set(m.state_dict());m.load_state_dict(sd,strict=True);print('strict HICO QPIC',len(sd),sha(p),flush=True);return m.to(dev),PostProcessHOI(0)
def sizes(w,h):
 v=800
 if max(w,h)/min(w,h)*v>1333:v=int(round(1333*min(w,h)/max(w,h)))
 return (v,int(v*h/w)) if w<h else (int(v*w/h),v)
def run():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='';torch.set_num_threads(1);m,post=build('cpu');maxn=int(sys.argv[1]) if len(sys.argv)>1 else 96;ids={};t=time.monotonic()
 with torch.inference_mode():
  for j,r in enumerate(roster()[:maxn]):
   fn=r['file'];p=D/'blind'/(Path(fn).stem+'.json.gz')
   if not p.exists():
    im=Image.open(R/'datasets/Train2000/visible'/fn).convert('RGB');w,h=im.size;wh=sizes(w,h);im=im.resize(wh,Image.Resampling.BILINEAR);x=TF.normalize(TF.to_tensor(im),[.485,.456,.406],[.229,.224,.225]);out=m([x]);v=post(out,torch.tensor([[1,1]]))[0];scores,verbs=v['verb_scores'].max(1)
    sub,ob=v['sub_ids'],v['obj_ids'];assert len(scores)==len(sub)==len(ob)==100;bb=v['boxes'].clamp(0,1);rows=[[int(v['labels'][oi]),int(verb),float(s),b1,b2] for oi,verb,s,b1,b2 in zip(ob.tolist(),verbs.tolist(),scores.tolist(),bb[sub].tolist(),bb[ob].tolist())]
    save(p,{'name':fn,'wh':[w,h],'pairs':rows})
   ids[fn]=sha(p)
   if j%8==0:print(j+1,'blind OK',round(time.monotonic()-t,2),flush=True)
 save(D/('seal-%s.json'%maxn),{'n':len(ids),'rows':ids,'gt_or_prior':False,'model_sha256':sha(D/'donor/qpic_resnet50_hico.pth')})
if __name__=='__main__':run()
