"""RepPoints native paired training mechanics, exact N3 7ec041f2; no runner side effects."""
import hashlib, importlib.util, json, os, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_iou, deform_conv2d, sigmoid_focal_loss

H=Path.home();R=H/'projects/mmd';SSD=H/'.local/share/mmd-q-ssd-20261221'
D=SSD/'cli-night-1222/n3-reppoints';OLD=R/'runs/research/rp9-b700-20261217a-recovery'
DONOR='91babaa2b6d3a8a2249e88fae47dfc4ac3e6db01ecdd5b1532b6b7dde99d0e71'
ADAPT='e73c797c514f8e4088560d655e8e2d08b51df27140f5dff5b20b406232aa3744'
LEGACY='1ed38aeb3a838e72553c0bea6a9f9d24a28e5738c06fd17830fbb79408aa616c'
TRAIN='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
H600='29e19737efd1f8e7098f60062e8a6b5ab7d7f2c9ce02ec3c4cbfafe952720616'
CONTRACT='7ec041f276bdeb7dacb36f5e5fa5d9de66e3e40b'
STEPS=5600;EPOCH=700;CAP=int(7.6*(1<<30))
REFINE=('bbox_head.reppoints_pts_refine_conv.weight','bbox_head.reppoints_pts_refine_out.weight','bbox_head.reppoints_pts_refine_out.bias')
NATIVE_SPEC={'score_thr':.05,'score_strict_greater':True,'nms_iou':.50,'max_per_img':100,'nms_pre':1000,
             'before_native_stage':'shared per-level sigmoid Top1000, before .05, valid boxes and native class NMS',
             'provenance_xyxy':'absolute original-image pixels before clipping','rows_xyxy':'absolute original-image pixels after clipping',
             'level':'zero based P3-P7','cell':'zero based y/x in native padded level'}
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def pin(path,dig):
 assert sha(path)==dig,(str(path),dig)
 return path
def load_legacy():
 p=pin(OLD/'rp9.py',LEGACY);s=importlib.util.spec_from_file_location('n3_pinned_rp9',p)
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 assert m.JOB==OLD and m.WGT==DONOR
 m.cv2.setNumThreads(1)
 return m
def tensors_hash(data):
 h=hashlib.sha256()
 for k,t in sorted(data.items()):
  h.update(json.dumps([k,list(t.shape),str(t.dtype)],separators=(',',':')).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def manifest_train(old):
 p=pin(R/'runs/data/mmd-r11-coco/train.json',TRAIN);d=json.loads(p.read_bytes())
 assert tuple(c['name'] for c in d['categories'])==old.NAMES and [c['id'] for c in d['categories']]==list(range(12))
 assert len(d['images'])==1400 and len(d['annotations'])==10389
 gt={}
 for a in d['annotations']:
  x,y,w,h=a['bbox'];assert min(w,h)>0 and not a.get('iscrowd',0) and 0<=a['category_id']<12
  gt.setdefault(a['image_id'],[]).append([x,y,x+w,y+h,a['category_id']])
 out=[]
 for m in d['images']:
  q=Path(m['file_name']);assert not q.is_absolute() and '..' not in q.parts
  path=old.RGB/q;assert path.is_file() and path.resolve().is_relative_to(old.RGB.resolve())
  out.append((q.stem,path,m['width'],m['height'],gt.get(m['id'],[])))
 assert len({r[0] for r in out})==1400
 return out
def manifest_h600():
 p=pin(R/'runs/research/astra-r9-solov2-r50-native-mask-h600-20261221a/h600-images.tsv',H600);rows=[v.split('\t') for v in p.read_text().splitlines()]
 assert len(rows)==len({a[0] for a in rows})==600
 return rows
def schedule():
 g=np.random.default_rng(46);order=[];flip=[]
 for _ in range(8):
  order.extend(g.permutation(1400).tolist());flip.extend((g.random(1400)<.5).tolist())
 assert len(order)==len(flip)==11200
 assert all(len(set(order[j:j+1400]))==1400 for j in range(0,len(order),1400))
 return order,flip
def multiplier(u):
 assert 1<=u<=STEPS
 if u<=500:return .001+.999*u/500
 return .1+.45*(1+np.cos(np.pi*(u-500)/5100))
def lr(u):return .000625*float(multiplier(u))

class Pair(nn.Module):
 def __init__(self,phase,dev,c_snapshot=None):
  super().__init__(); self.old=load_legacy(); assert phase in ('a','b');self.phase=phase;self.dev=torch.device(dev)
  sd=self.old.inventory(); assert len(sd)==371
  self.m=self.old.Model(sd,dev,True).eval(); del sd
  original=torch.load(pin(OLD/'adapt_cls.pth',ADAPT),map_location='cpu',weights_only=True)
  assert tuple(sorted(original))==tuple(sorted(self.m.learn)) and len(original)==12 and sum(t.numel() for t in original.values())==2363916
  self.initial_class=tensors_hash(original)
  if phase=='b':
   assert c_snapshot is not None and set(c_snapshot)==set(original)
   for k,t in c_snapshot.items():assert t.shape==original[k].shape and t.dtype==original[k].dtype and torch.isfinite(t).all()
   original=c_snapshot
  self.cls_seed=tensors_hash(original);self.m.learn.load_state_dict(original,strict=True)
  self.m.learn.requires_grad_(phase=='a')
  base={k:self.m.state[k].detach() for k in REFINE}
  assert len(base)==3 and sum(t.numel() for t in base.values())==594450
  self.refine_seed=tensors_hash(base);self.ref=nn.ModuleDict()
  for arm in ('O',) if phase=='a' else ('T','S'):
   self.ref[arm]=nn.ParameterDict({k.replace('.','__'):nn.Parameter(t.clone()) for k,t in base.items()})
  self.groups={'cls':self.m.learn,'O':self.ref['O']} if phase=='a' else {k:self.ref[k] for k in ('T','S')}
  self.arm_names=('C','O') if phase=='a' else ('T','S')
  assert not self.m.b.training and not any(t.requires_grad for t in self.m.b.parameters())
  assert all(not t.requires_grad for k,t in self.m.state.items() if not (k.startswith('bbox_head.cls_convs.') or k.startswith('bbox_head.reppoints_cls_')))
 def initial_features(self, xs, shapes):
  # Each frame keeps original resized canvas and native 32 pad. Stack only equal resized shapes.
  one=len(xs)==1
  shared=one or shapes[0][:2]==shapes[1][:2]
  blocks=[torch.cat(xs,0)] if shared else xs
  out=[]
  with torch.no_grad():
   for block in blocks:
    levels=[]
    for z,st in zip(self.m.features(block),self.old.STR):
     s=self.m.tower(z,'reg');k='bbox_head.reppoints_'
     pts=self.m.conv(F.relu(self.m.conv(s,k+'pts_init_conv')),k+'pts_init_out')
     off=(.9*pts.detach()+.1*pts)-self.m.base
     y,x=torch.meshgrid(torch.arange(pts.shape[-2],device=pts.device),torch.arange(pts.shape[-1],device=pts.device),indexing='ij')
     grid=torch.stack([x,y,x,y],-1).reshape(-1,4)
     initial=(self.m.moment(pts).permute(0,2,3,1).reshape(len(pts),-1,4)+grid)*st
     levels.append((z,s,pts.detach(),off.detach(),grid,initial,st))
    out.append(levels)
  return out,shared
 def decode_blocks(self, blocks, arms):
  data=[]
  k='bbox_head.reppoints_'
  for lev in blocks:
   rows=[]
   for z,s,pts,off,grid,init,st in lev:
    cls=self.m.conv(F.relu(self.m.dcn(self.m.tower(z,'cls'),off,k+'cls_conv')),k+'cls_out')
    loc={}
    for arm in arms:
     if arm=='C':
      w=[self.m.state[n] for n in REFINE]
     else:
      w=[self.ref[arm][n.replace('.','__')] for n in REFINE]
     a=deform_conv2d(s,off,w[0],padding=(1,1))
     ref=F.conv2d(F.relu(a),w[1],w[2],padding=w[1].shape[-1]//2)+pts
     loc[arm]=(self.m.moment(ref).permute(0,2,3,1).reshape(len(ref),-1,4)+grid)*st
    rows.append((cls.permute(0,2,3,1).reshape(len(cls),-1,12),init,loc,st,cls.shape[-2:]))
   for sample_ind in range(len(rows[0][0])):
    data.append([(f[sample_ind],i[sample_ind],{a:b[sample_ind] for a,b in l.items()},st,sh) for f,i,l,st,sh in rows])
  return data
 def plan_outputs(self,x,shape,arms):
  blocks,shared=self.initial_features(x,shape)
  rows=self.decode_blocks(blocks,arms)
  assert len(rows)==len(x) and (len(blocks)==1)==shared
  return rows,shared

def assign(logit,ini,gt):
 if len(gt):
  with torch.no_grad():
   ov=box_iou(ini,gt[:,:4]);best,ix=ov.max(1);keep=(best<.4)|(best>=.5);pos=best>=.5
   bestgt=ov.max(0).values
   if (bestgt<=0).any():raise RuntimeError(f'preserved source low-quality tie: zero IoU GT {int((bestgt<=0).sum())}; NO update')
   for j in range(len(gt)): # keep matching order of the pinned historical implementation
    m=ov[:,j]==bestgt[j];pos[m]=True;ix[m]=j;keep[m]=True
  y=torch.zeros_like(logit);y[pos,gt[ix[pos],4].long()]=1.
 else:
  keep=torch.ones_like(logit[:,0],dtype=torch.bool);y=torch.zeros_like(logit);pos=torch.zeros_like(keep);ix=torch.zeros_like(keep,dtype=torch.long)
 return keep,pos,ix,y

def reg_term(arm,box,g,st,den):
 d=(box-g)/(4*st[:,None]);wh=g[:,2:4]-g[:,:2];w,h=wh.unbind(1)
 assert (wh>0).all()
 aa=2*h/(w+h);bb=2*w/(w+h)
 if arm=='O': a=b=torch.ones_like(aa)
 elif arm=='T': a,b=aa,bb
 else: assert arm=='S';a,b=bb,aa
 weight=torch.stack((a,b,a,b),1)
 torch.testing.assert_close(weight.sum(1),torch.full_like(a,4),rtol=1e-6,atol=1e-6)
 z=(F.smooth_l1_loss(d,torch.zeros_like(d),beta=.11,reduction='none')*weight).sum()/den
 with torch.no_grad():
  slope=(d/.11).clamp(-1,1)*weight/(4*st[:,None]*den)
  grad_axes=[float(slope[:,[0,2]].abs().sum()),float(slope[:,[1,3]].abs().sum())]
 return z,grad_axes,weight

def objectives(model, records, flip):
 im=[];gt=[];shapes=[]
 for rec,do in zip(records,flip):
  x,g,sh=model.old.sample(rec,bool(do));im.append(x.to(model.dev));gt.append(g.to(model.dev));shapes.append(sh)
 arms=('O',) if model.phase=='a' else ('T','S')
 rows,shared=model.plan_outputs(im,shapes,arms); all_terms={k:[] for k in model.groups}
 axes={k:[0.,0.] for k in arms};stats=[]
 for row,g in zip(rows,gt):
  pred=torch.cat([t[0] for t in row]);ini=torch.cat([t[1] for t in row]);stride=torch.cat([ini.new_full((len(t[1]),),t[3]) for t in row])
  keep,pos,ix,y=assign(pred,ini,g);den=pos.sum().clamp_min(1)
  if model.phase=='a':all_terms['cls'].append(sigmoid_focal_loss(pred[keep],y[keep],alpha=.25,gamma=2.,reduction='sum')/den)
  wt={}
  for arm in arms:
   r=torch.cat([t[2][arm] for t in row])
   if not pos.any():loss=r.sum()*0; grad=[0.,0.]
   else:
    loss,grad,wt[arm]=reg_term(arm,r[pos],g[ix[pos],:4],stride[pos],den)
   all_terms[arm].append(loss)
   axes[arm]=[v+z for v,z in zip(axes[arm],grad)]
  changed=0
  if model.phase=='b' and pos.any():
   assert torch.equal(wt['T'][:,[1,0,3,2]],wt['S']) and torch.equal(wt['T'].sort(1).values,wt['S'].sort(1).values)
   changed=int((wt['T'][:,0]!=wt['S'][:,0]).sum())
  stats.append({'targets':len(g),'assigned_positive':int(pos.sum()),'changed_axis_positive':changed,'candidate_cells':int(len(pred))})
 assert len(stats)==2 and len(im)==2
 losses={k:torch.stack(z).mean() for k,z in all_terms.items()};assert all(v.dtype==torch.float32 and torch.isfinite(v) for v in losses.values())
 return losses,{'image_supervision':stats,'canvas':[[int(t) for t in x.shape[-2:]] for x in im],
                'resized_shapes':[list(sh[:2]) for sh in shapes],'true_stack':shared,'pixel_box_output_axis_grad_l1':{k:[v/2 for v in a] for k,a in axes.items()}}

@torch.inference_mode()
def native(model,image,shape):
 rows,_=model.plan_outputs([image],[shape],model.arm_names);rows=rows[0]
 rh,rw,w,h=shape; device=image.device
 selected=[]
 for level,(cl,init,loc,_,hw) in enumerate(rows):
  p=cl.sigmoid().flatten()
  score,ix=torch.topk(p,min(1000,len(p)),sorted=True)
  assert torch.isfinite(score).all()
  cell=(ix//12);y=cell//hw[1];x=cell%hw[1]
  selected.append((score,ix%12,y,x,level,init[cell],{k:b[cell] for k,b in loc.items()}))
 scores=torch.cat([q[0] for q in selected]); cls=torch.cat([q[1] for q in selected])
 grid=[(l,int(y),int(x),int(c)) for q in selected for l,ys,xs,cs in [(q[4],q[2].tolist(),q[3].tolist(),q[1].tolist())] for y,x,c in zip(ys,xs,cs)]
 assert len(grid)==len(set(grid))==len(scores)
 init=torch.cat([q[5] for q in selected]);scales=init.new_tensor([w/rw,h/rh,w/rw,h/rh])
 init=(init*scales).tolist()
 res={}
 for arm in model.arm_names:
  source=torch.cat([q[6][arm] for q in selected]);assert torch.isfinite(source).all()
  raw=(source*scales).tolist()
  p=source.clone()
  p[:,[0,2]]=p[:,[0,2]].clamp(0,rw)*(w/rw)
  p[:,[1,3]]=p[:,[1,3]].clamp(0,rh)*(h/rh)
  # Exact legacy per-level Top1000 then strictly >.05, valid geometry, class NMS and cap.
  flags=(scores>.05)&(p[:,2]>p[:,0])&(p[:,3]>p[:,1])
  admitted=torch.nonzero(flags).flatten()
  active=admitted[batched_nms(p[admitted],scores[admitted],cls[admitted],.50)[:100]]
  ai=active.tolist();fwd={k:j for j,k in enumerate(ai)}
  accepted=[[c,s,*box] for c,s,box in zip(cls[active].tolist(),scores[active].tolist(),p[active].tolist())]
  before=[]
  for j,(l,cy,cx,c) in enumerate(grid):
   before.append(dict(level=l,cell_y=cy,cell_x=cx,**{'class':c},score=None,initial_xyxy=init[j],refined_xyxy=raw[j],native_index=fwd.get(j)))
  for q,score in zip(before,scores.tolist()):q['score']=score
  res[arm]={'rows':accepted,'provenance':[before[j] for j in ai],'before_native':before}
 return res
