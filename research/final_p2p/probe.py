import os,sys,ast,hashlib,time,types,io,contextlib
from pathlib import Path
import numpy as np,torch
from torch import nn
from PIL import Image
import torchvision.transforms as tx
from torchvision.models.vgg import make_layers,cfgs
B=Path.home()/'.local/share/mmd-q-ssd-20261221';D=B/'dot-p2pnet-final-1222';R=Path.home()/'projects/mmd';sys.path.insert(0,str(B/'dot-pose-final-1222'));from freeze import sha,load,save,cmod
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def roster(s):return load(B/'dot-pose-final-1222'/('roster-'+s+'.json'))
def builder():
 namespace={'torch':torch,'nn':nn,'np':np,'NestedTensor':torch.Tensor}
 for fname,digest,keep in [('upstream-backbone.py','3c61ad83d763fb96c71e80fd7cfed801aba587921e43ea7416789f7200730e39',['BackboneBase_VGG']),('upstream-p2pnet.py','a3705b70b9253f37babe437fc79f1be8a7a05563ac2f2430a4dfbda3f21546a0',['RegressionModel','ClassificationModel','generate_anchor_points','shift','AnchorPoints','Decoder','P2PNet'])]:
  p=D/'donor'/fname;assert sha(p)==digest;m=ast.parse(p.read_text());m.body=[x for x in m.body if getattr(x,'name',None) in keep];assert len(m.body)==len(keep);exec(compile(m,str(p),'exec'),namespace)
 back=namespace['BackboneBase_VGG'](types.SimpleNamespace(features=make_layers(cfgs['D'],batch_norm=True)),256,'vgg16_bn',True);m=namespace['P2PNet'](back,row=2,line=2).eval()
 p=D/'donor/SHTechA-official.pth';h=hashlib.sha1(f'blob {p.stat().st_size}\0'.encode())
 with p.open('rb') as fp:
  for piece in iter(lambda:fp.read(2**20),b''):h.update(piece)
 assert h.hexdigest()=='e22d01a7e29cbb6db61af5211b8b1a00cdcf7e71',h.hexdigest()
 ck=torch.load(p,map_location='cpu',weights_only=True);st=ck['model'];assert set(m.state_dict())==set(st);m.load_state_dict(st,strict=True);print('strict model read:',len(st),'SHA256',sha(p),flush=True);return m
def run():
 torch.set_num_threads(1);m=builder();Tf=tx.Compose([tx.ToTensor(),tx.Normalize([.485,.456,.406],[.229,.224,.225])]);hidden={}
 m.fpn.register_forward_hook(lambda module,inputs,outputs:hidden.update({'ft':outputs[1]}))
 for split in 'AB':
  ids={};q=D/'preds'/split;q.mkdir(parents=True,exist_ok=True)
  for j,r in enumerate(roster(split)):
   p=q/(Path(r['file']).stem+'.npz')
   if not p.exists():
    rgb=Image.open(R/'datasets/Train2000/visible'/r['file']).convert('RGB');w,h=rgb.size;ww,hh=w//128*128,h//128*128
    with torch.inference_mode():
     im=Tf(rgb.resize((ww,hh),Image.Resampling.LANCZOS))[None]
     o=m(im);pt=o['pred_points'][0];assert pt.shape[0]==(ww//8)*(hh//8)*4;conf=o['pred_logits'][0].softmax(-1)[:,1]
     ix=((conf>.5)&(pt[:,0]>=0)&(pt[:,0]<ww)&(pt[:,1]>=0)&(pt[:,1]<hh)).nonzero().view(-1);ix=ix[torch.argsort(conf[ix],descending=True,stable=True)[:100]]
     coords=pt[ix]/torch.tensor([ww,hh]);fv=hidden['ft'][0].flatten(1).T[ix//4]
     tmp=p.with_suffix('.part')
     with tmp.open('xb') as f:np.savez_compressed(f,xy=coords.numpy(),score=conf[ix].numpy(),ft=fv.numpy(),wh=np.array([w,h]));f.flush();os.fsync(f.fileno())
     tmp.rename(p)
   ids[r['file']]=sha(p)
   if j%8==0:print('CPU',split,j+1,flush=True)
  save(D/(split+'-seal.json'),{'preds':ids,'gt_used':False,'donor':sha(D/'donor/SHTechA-official.pth')})
if __name__=='__main__':run()
