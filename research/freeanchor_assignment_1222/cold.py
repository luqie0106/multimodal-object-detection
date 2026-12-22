"""Real Train1400 raw FreeAnchor classification/localization coupling test, CPU only."""
from pathlib import Path as P
import argparse,collections,copy,hashlib,json,os,sys,time
R=P('/home/luqie/projects/mmd')
U=R/'external/mmdetection-r18'
D=R/'runs/research/astra-codino-prep-20261217a/v1/py'
N=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor'
sys.path[:0]=[str(R),str(U),str(D)]
from r18_ops import install
install()
import torch,cv2,numpy as np
from mmdet.utils import register_all_modules
from mmdet.registry import MODELS
from mmengine.config import Config
from torchvision.ops import box_iou
from torch import nn
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def build():
 torch.set_num_threads(1);cv2.setNumThreads(0);torch.manual_seed(46)
 register_all_modules(init_default_scope=True)
 cfg=Config.fromfile(str(U/'configs/free_anchor/freeanchor_r50_fpn_1x_coco.py'));cfg.model.backbone.init_cfg=None
 m=MODELS.build(cfg.model); p=N/'retinanet_free_anchor_r50.pth'
 assert sha(p)=='0f67375f376bbe3ef82d83bd95f8af3c33b8c69ca160e65e65d853052dc89060'
 raw=torch.load(p,weights_only=False,map_location='cpu')['state_dict']
 miss,extra=m.load_state_dict(raw,strict=False)
 assert not [k for k in miss if not k.endswith('num_batches_tracked')],(miss,extra)
 assert not extra,extra
 m.eval().requires_grad_(False);h=m.bbox_head
 old=h.retina_cls; n=h.num_base_priors
 new=nn.Conv2d(old.in_channels,12*n,3,padding=1);nn.init.normal_(new.weight,std=.01);nn.init.constant_(new.bias,-4.59512)
 with torch.no_grad():
  for a in range(n):
   for ci,mi in [(0,0),(8,1),(1,5),(2,6)]:
    new.weight[a*12+mi].copy_(old.weight[a*80+ci]);new.bias[a*12+mi]=old.bias[a*80+ci]
 h.retina_cls=new;h.num_classes=12;h.cls_out_channels=12;h.retina_reg.requires_grad_(True)
 return m,len(raw)
def inputs(info,anns):
 b=cv2.imread(str(R/'datasets/Train2000/visible'/info['file_name']))
 oh,ow=b.shape[:2];assert (oh,ow)==(info['height'],info['width'])
 scale=1024/max(ow,oh);size=(round(ow*scale),round(oh*scale)); x=torch.from_numpy(cv2.resize(b,size)).permute(2,0,1).contiguous()
 boxes=[];labels=[]
 for a in anns:
  xx,yy,w,h=a['bbox']
  if min(w,h)>0 and not a.get('iscrowd',0):
   x1=max(0,xx);y1=max(0,yy);x2=min(ow,xx+w);y2=min(oh,yy+h)
   if x2>x1 and y2>y1:boxes.append([x1*size[0]/ow,y1*size[1]/oh,x2*size[0]/ow,y2*size[1]/oh]);labels.append(a['category_id'])
 from mmengine.structures import InstanceData
 return x,InstanceData(bboxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),labels=torch.tensor(labels,dtype=torch.long))
def alternate(cls,bp,anchors,gt,hd):
 a=gt.bboxes; lab=gt.labels
 if len(a)==0:return None
 kval=hd.pre_anchor_topk
 q=box_iou(a,anchors); sim,ids=q.topk(kval,dim=1,sorted=False); box=anchors[ids]; target=hd.bbox_coder.encode(box,a[:,None].expand_as(box))
 pr=cls[ids].gather(2,lab[:,None,None].expand(-1,kval,1)).squeeze(-1)
 bl=torch.exp(-hd.loss_bbox(bp[ids],target,reduction_override='none').sum(-1))
 # Match adjacent static IoU ranks within the same 50 candidates. No changed bag membership, candidate counts, targets, or score histograms.
 order=torch.argsort(sim,dim=1,stable=True);ix=torch.arange(kval,device=a.device)^1
 perm=order.gather(1,ix[None].expand_as(order)).gather(1,order.argsort(1))
 br=bl.gather(1,perm);T=hd.positive_bag_loss(pr,bl);S=hd.positive_bag_loss(pr,br)
 return T,S,dict(objects=len(a),primary_changed=int(((pr*br).argmax(1)!=(pr*bl).argmax(1)).sum()),mean_static_iou_gap=float((sim-sim.gather(1,perm)).abs().mean()),marginal_preserved=bool(torch.equal(br.sort(1).values,bl.sort(1).values)))
def probe(n,filename):
 m,nt=build();hd=m.bbox_head
 ann=R/'runs/data/mmd-r11-coco/train.json';assert sha(ann)=='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
 a=json.loads(ann.read_bytes());grp=collections.defaultdict(list)
 for y in a['annotations']:grp[y['image_id']].append(y)
 order=np.random.default_rng(46).permutation(len(a['images']))[:n]
 summary=[]
 for ind in order:
  item=a['images'][int(ind)];x,g=inputs(item,grp[item['id']])
  if not len(g):continue
  batch=m.data_preprocessor(dict(inputs=[x]),False)['inputs']
  with torch.no_grad():f=m.extract_feat(batch); out=[(hd.cls_convs(v) if isinstance(hd.cls_convs,nn.Sequential) else tower(hd.cls_convs,v), tower(hd.reg_convs,v)) for v in f]
  cs=[hd.retina_cls(v) for v,_ in out]; bs=[hd.retina_reg(w) for _,w in out];cls=torch.cat([v.permute(0,2,3,1).reshape(-1,12) for v in cs]).sigmoid();bp=torch.cat([w.permute(0,2,3,1).reshape(-1,4) for w in bs]); anchors=torch.cat(hd.prior_generator.grid_priors([v.shape[-2:] for v in cs],device='cpu'))
  boxprob,orig,num=hd.positive_loss_single(cls,bp,anchors,g); T,S,one=alternate(cls,bp,anchors,g,hd)
  err=float((T.detach()-orig.detach()).abs().max());assert err<1e-4,(err,item)
  neg=hd.negative_bag_loss(cls,boxprob).sum()/max(1,num*hd.pre_anchor_topk);layers=[hd.retina_cls.weight,hd.retina_reg.weight]
  grads=[]
  for i,z in enumerate([T,S]):
   v=torch.autograd.grad(z.mean()+neg,layers,retain_graph=(i==0));grads.append([p.detach().flatten() for p in v])
  one.update(file=item['file_name'],native_T_max_abs_error=err,positive_T=float(T.detach().mean()),positive_S=float(S.detach().mean()),negative_same=float(neg.detach()),cls_grad_relative_difference=float((grads[0][0]-grads[1][0]).norm()/grads[0][0].norm().clamp_min(1e-20)),reg_grad_relative_difference=float((grads[0][1]-grads[1][1]).norm()/grads[0][1].norm().clamp_min(1e-20)))
  summary.append(one)
  print(json.dumps(one),flush=True)
 result=dict(donor_state_keys=nt,protocol='R50 official FreeAnchor, common native class+reg towers, real Train1400; two positive objectives, exact same official negative objective',rows=summary)
 p=P(filename);p.write_text(json.dumps(result,allow_nan=False,indent=1))
def tower(mods,x):
 for m in mods:x=m(x)
 return x
if __name__=='__main__':
 ag=argparse.ArgumentParser();ag.add_argument('count',type=int);ag.add_argument('out');az=ag.parse_args();probe(az.count,az.out)
