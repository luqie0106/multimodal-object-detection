"""Shared frozen A700 ROI classifier, no bbox regressor, fixed 1 class/box."""
from grid import *
import ctypes,select
if __name__=='__main__':
 if len(sys.argv)>1 and not (D/'blind-mask-seal.json').is_file():
  fd=ctypes.CDLL(None).pidfd_open(int(sys.argv[1]),0)
  if fd>=0:q=select.poll();q.register(fd,select.POLLIN);q.poll();os.close(fd)
 import torch
 import torch.nn.functional as F
 sys.path.insert(0,str(R/'runs/research/astra-profile-20261221a/source'));import detector as d
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python'
 torch.set_num_threads(1);d.cv2.setNumThreads(1);seal=json.loads((D/'blind-mask-seal.json').read_bytes());assert len(seal['rows'])==8
 p=BASE/'codex-new-boxes-1222/out/landing/epoch-10.pt';assert sha(p)=='17baea0a2458f251c775400399022716351eccea60b1395aa999975ba2af6b3e'
 ck=torch.load(p,map_location='cpu',weights_only=False);assert ck['steps']==700 and ck['epoch']==10
 P=ck['model']; W,b=P['O.cls.weight'],P['O.cls.bias'];assert W.shape==(13,1024)
 m=d.Profiles(R/'runs/research/astra-profile-cpu-20261221a/73cbd019.pth').eval().base;roi=m.roi_heads;st=time.monotonic();banks={}
 with torch.inference_mode():
  for sc,name in sel():
   p=D/(Path(name).stem+'-masks.json.gz');assert sha(p)==seal['rows'][name];z=json.loads(gzip.decompress(p.read_bytes()));ww,hh=z['wh']
   ten=d.image(dict(file_name=name,width=ww,height=hh));im,_=m.transform([ten]);fmap=m.backbone(im.tensors);h,w=im.image_sizes[0]
   g=torch.tensor([q['bbox'] for q in z['masks']],dtype=torch.float).reshape(-1,4);g[:,2:]+=g[:,:2];g*=torch.tensor([w/ww,h/hh,w/ww,h/hh])
   sh=g.clone();sh[:,0],sh[:,2]=w-g[:,2],w-g[:,0]
   rpn=m.rpn(im,fmap)[0][0][:len(g)]
   assert len(g)==len(sh)==len(rpn)
   banks[name]={}
   for a,boxes in [('T',g),('S',sh),('F',rpn)]:
    if len(boxes):
     ft=torch.cat([roi.box_head(t) for t in roi.box_roi_pool(fmap,[boxes],im.image_sizes).split(32)]);pr=F.linear(F.layer_norm(ft,(1024,)),W,b).softmax(-1)[:,1:];val,ix=pr.max(1);xy=boxes/torch.tensor([w,h,w,h]);ans=sorted([[int(c),float(v),*b.tolist()] for c,v,b in zip(ix,val,xy)],key=lambda row:(-row[1],row[0],*row[2:]))
    else:ans=[]
    banks[name][a]=ans
   print(name,len(g),'CPU classify OK',flush=True)
 save(D/'blind-native.json.gz',banks);save(D/'class-seal.json',{'prediction_sha':sha(D/'blind-native.json.gz'),'inputs':sha(D/'blind-mask-seal.json'),'head_sha':sha(BASE/'codex-new-boxes-1222/out/landing/epoch-10.pt'),'labels_read':False})
