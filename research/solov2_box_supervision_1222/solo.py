"""Box-supervised native SOLO grid masks (not box refinement). Frozen prospective protocol."""
import os,sys,argparse,json,hashlib,math,random,time,copy,gzip,subprocess,tempfile,collections,itertools
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.nn import functional as F
P=Path; R=P.home()/'projects/mmd'; A=R/'runs/research/astra-r9-solov2-r50-native-mask-h600-20261221a'
DATA=R/'runs/data/mmd-r11-coco/train.json'; OUT=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/solo'
BIND='SOLO-native-proj-affinity-v1'; ARMS=('O','S','T'); GRID=(40,36,24,16,12)
SCALE=((1,96),(48,192),(96,384),(192,768),(384,2048)); MAP={0:0,1:5,2:6,8:1}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def boot():
 ops=R/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a/code/ops.py'
 old=R/'runs/research/astra-codetr-swinb-frozen-20261218a'
 assert sha(ops)=='95c94d484b6c6de1fb7e646a6d69f63f1b009447cff468dca8907cc3112b9035'
 sys.path[:0]=[str(ops.parent),str(old/'upstream'),str(old/'tx-pure')]
 import ops as compat;compat.install()
 from mmcv import Config
 from mmdet.apis import init_detector
 config=Config.fromfile(str(A/'source-ops-r1/configs/solov2/solov2_r50_fpn_3x_coco.py'))
 model=init_detector(config,None,device='cpu'); weights=A/'source/official.pth'
 assert sha(weights)=='fed092d42be40a73a5ae4fabba19faef5a9f76f06688f3863e595ca6f2d060c6'
 model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['state_dict'],strict=True)
 return model.requires_grad_(False).eval()
class Branch(nn.Module):
 def __init__(self,h):
  super().__init__(); self.k=copy.deepcopy(h.conv_kernel); self.c=nn.Conv2d(512,12,3,padding=1)
  nn.init.normal_(self.c.weight,0,.01);nn.init.constant_(self.c.bias,math.log(.01/.99))
  with torch.no_grad():
   for i,j in MAP.items():self.c.weight[j].copy_(h.conv_cls.weight[i]);self.c.bias[j].copy_(h.conv_cls.bias[i])
  self.b=nn.Sequential(nn.Conv2d(256,16,1),nn.GroupNorm(4,16),nn.ReLU(),nn.Conv2d(16,256,1))
  nn.init.zeros_(self.b[-1].weight);nn.init.zeros_(self.b[-1].bias);self.requires_grad_(True)
 def forward(self,cached):
  cf,kf,base=cached
  return [self.k(v) for v in kf],[self.c(v) for v in cf],base+self.b(base)
@torch.no_grad()
def encode(model,im):
 from mmdet.models.dense_heads.solov2_head import generate_coordinate
 h=model.mask_head; feats=model.extract_feat(im); base=h.mask_feature_head(feats);c=[];k=[]
 for i,v in enumerate(h.resize_feats(feats)):
  kc=F.interpolate(torch.cat((v,generate_coordinate(v.size(),v.device)),dim=1),size=GRID[i],mode='bilinear',align_corners=False)
  cc=kc[:,:-2].contiguous();kc=kc.contiguous()
  for m in h.kernel_convs:kc=m(kc)
  for m in h.cls_convs:cc=m(cc)
  k.append(kc);c.append(cc)
 return c,k,base
def readimage(path):
 rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB); hh,ww=rgb.shape[:2]
 scale=min(896/max(ww,hh),640/min(ww,hh)); w,h=round(ww*scale),round(hh*scale)
 rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_LINEAR)
 return rgb,dict(img_shape=(h,w,3),ori_shape=(hh,ww,3),scale_factor=np.array([w/ww,h/hh,w/ww,h/hh],np.float32))
def prep(rows,device):
 rs=[readimage(p) for p in rows]; H=math.ceil(max(m['img_shape'][0] for _,m in rs)/32)*32;W=math.ceil(max(m['img_shape'][1] for _,m in rs)/32)*32
 batch=[]; labs=[]; metas=[]
 for rgb,m in rs:
  h,w=rgb.shape[:2];pad=np.zeros((H,W,3),np.float32);pad[:h,:w]=(rgb-np.array([123.675,116.28,103.53],dtype=np.float32))/np.array([58.395,57.12,57.375],dtype=np.float32);batch.append(pad.transpose(2,0,1))
  # CIE Lab of actual downsampled pixels, color evidence only, not target masks.
  col=np.zeros((H,W,3),np.float32);col[:h,:w]=rgb/255.
  labs.append(cv2.cvtColor(cv2.resize(col,(W//4,H//4),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2LAB));m['pad_shape']=(H,W,3);metas.append(m)
 return torch.from_numpy(np.stack(batch)).to(device),labs,metas
def targets(ann,meta,lab,device):
 h,w,_=meta['pad_shape'];hh,ww=lab.shape[:2];sx,sy=meta['scale_factor'][:2]
 locs={}; collision=0; nt=0
 for a in sorted(ann,key=lambda x:x['area'],reverse=True):
  if a.get('iscrowd',0):continue
  x,y,bw,bh=a['bbox']; x0=x*sx;y0=y*sy;bw*=sx;bh*=sy
  if not(bw>0 and bh>0):continue
  area=math.sqrt(bw*bh); cx=x0+bw/2;cy=y0+bh/2
  for lev,((lo,hi),g) in enumerate(zip(SCALE,GRID)):
   if not lo<=area<=hi:continue
   gx=min(g-1,max(0,int(cx/w*g)));gy=min(g-1,max(0,int(cy/h*g)));key=(lev,gy,gx)
   if key in locs:collision+=1
   locs[key]=(a['category_id'],float(x0),float(y0),float(bw),float(bh),a['id']);nt+=1
 # Fixed paired mask/grid-readout targets, no sample selection by predictions.
 X=np.arange(ww)*4+2;Y=np.arange(hh)*4+2
 out=[]
 for (lev,gy,gx),(cl,x,y,bw,bh,aid) in locs.items():
  xi=np.where((X>=x)&(X<x+bw))[0];yi=np.where((Y>=y)&(Y<y+bh))[0]
  if not len(xi):xi=np.array([min(ww-1,max(0,int((x+bw/2)/4)))])
  if not len(yi):yi=np.array([min(hh-1,max(0,int((y+bh/2)/4)))])
  pair=[]
  for dx,dy in ((1,0),(0,1),(1,1),(-1,1)):
   xs=xi[(xi+dx>=xi[0])&(xi+dx<=xi[-1])];ys=yi[(yi+dy>=yi[0])&(yi+dy<=yi[-1])]
   if not len(xs) or not len(ys):continue
   iy,ix=np.meshgrid(ys,xs,indexing='ij');v=np.sqrt(((lab[iy,ix]-lab[iy+dy,ix+dx])**2).sum(2))
   # All sites inside this target/offset are eligible. S permutes exact T weights w/o moving graph endpoints.
   true=np.exp(-v.ravel()/10).astype(np.float32);true[true<.3]=0
   if not np.any(true):continue
   pp=np.random.default_rng(46+int(aid)*2017+(dx+1)*13+dy).permutation(true.size)
   pair.append(tuple(torch.as_tensor(n,device=device) for n in ((iy*ww+ix).ravel(),((iy+dy)*ww+ix+dx).ravel(),true,true[pp])))
  out.append((lev,gy,gx,cl,xi,yi,pair))
 return out,collision,nt
def dice(x,y):
 return 1-(2*(x*y).sum()+1)/(x.square().sum()+y.square().sum()+1)
def obj(result,ts,arm):
 ks,cs,b=result; cc=[torch.zeros_like(z,dtype=torch.float32) for z in cs]; proj=[]; affin=[]; n=0; denom=0; diff=0
 for bi,rows in enumerate(ts):
  for lev,gy,gx,cl,xs,ys,edges in rows:
   cc[lev][bi,cl,gy,gx]=1;n+=1
   # Full-frame projection against box x/y intervals; never fill box as a mask label.
   m=(ks[lev][bi,:,gy,gx].float()@b[bi].float().flatten(1)).reshape(b.shape[-2:]);p=m.sigmoid()
   x=torch.zeros_like(p[0]);y=torch.zeros_like(p[:,0]); x[xs[0]:xs[-1]+1]=1;y[ys[0]:ys[-1]+1]=1
   proj.append((dice(p.amax(0),x)+dice(p.amax(1),y))*.5)
   if arm!='O' and edges:
    flat=m.flatten();total=flat.new_zeros(());wtotal=total.clone()
    for a,z,tw,sw in edges:
     w=tw if arm=='T' else sw
     pp=flat[a];qq=flat[z]
     # -log P(same binary state), numerically stable for saturated logits.
     cost=-torch.logaddexp(F.logsigmoid(pp)+F.logsigmoid(qq),F.logsigmoid(-pp)+F.logsigmoid(-qq))
     total=total+(cost*w).sum();wtotal=wtotal+w.sum()
    affin.append(total/wtotal.clamp_min(1e-8))
 losscls=b.new_zeros(())
 for c,t in zip(cs,cc):
  c=c.float();p=c.sigmoid();pt=t*p+(1-t)*(1-p)
  losscls+=(F.binary_cross_entropy_with_logits(c,t,reduction='none')*(1-pt).square()*(.25*t+.75*(1-t))).sum()
 losscls=losscls/max(n,1);pr=torch.stack(proj).mean() if proj else b.sum()*0;af=torch.stack(affin).mean() if affin else b.sum()*0
 return losscls+3*pr+.25*af,torch.stack([losscls,pr,af]).detach().cpu().tolist()
def load_data():
 assert sha(DATA)=='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
 d=json.load(open(DATA)); rows=d['images'];anns=collections.defaultdict(list)
 for a in d['annotations']:anns[a['image_id']].append(a)
 assert len(rows)==1400 and len(d['categories'])==12
 return rows,anns
def independent_read(p):
 d=torch.load(p,map_location='cpu',weights_only=False)
 assert d['contract']==BIND and tuple(d['branches'])==ARMS and len(d['order'])==len(set(d['order']))==1400 and d['cursor']==d['updates']*2
 for a in ARMS:
  v=d["branches"][a]; assert set(v["net"])==set(v["ema"])
  assert all(torch.isfinite(t).all() for t in [*v['net'].values(),*v['ema'].values()])
  assert len(v['opt']['state'])==len(v['net']) and all(int(slot['step'])==d['updates'] for slot in v['opt']['state'].values())
  assert v['scheduler']['last_epoch']==d['updates']
 assert set(d['rng'])=={'cpu','cuda','np','py'}; return d
def state_sha(state):
 h=hashlib.sha256()
 for k,t in sorted(state.items()):h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def signature(env):
 return {a:[state_sha(m.state_dict()),state_sha(e.state_dict())] for a,(m,e,o,s) in env.items()}
def save(path,env,order,step,device,used_data):
 if path.exists():raise RuntimeError('refusing to replace milestone '+str(path))
 state=dict(contract=BIND,updates=step,cursor=2*step,order=order,used_train_sha=sha(DATA),code_sha=sha(P(__file__)),input_parent_sha='fed092d42be40a73a5ae4fabba19faef5a9f76f06688f3863e595ca6f2d060c6',batch_size=2,amp=False,branches={a:dict(net=m.state_dict(),ema=e.state_dict(),opt=o.state_dict(),scheduler=s.state_dict()) for a,(m,e,o,s) in env.items()},rng={'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if device=='cuda' else [],'np':np.random.get_state(),'py':random.getstate()})
 tmp=path.with_suffix('.'+str(os.getpid())+'.pending')
 with open(tmp,'xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
 cp=subprocess.run([sys.executable,'-Bu',str(P(__file__).resolve()),'verify','--load',str(tmp)],check=True,capture_output=True,text=True)
 rec=json.loads(cp.stdout.strip().splitlines()[-1]);assert rec['sha256']==sha(tmp)
 os.replace(tmp,path); fd=os.open(path.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 return rec
def start(model,device):
 base=Branch(model.mask_head);env={}
 for a in ARMS:
  mod=copy.deepcopy(base).to(device);ema=copy.deepcopy(mod).requires_grad_(False);opt=torch.optim.AdamW(mod.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
  sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda ii: .1+.9*(1+math.cos(math.pi*min(ii,700)/700))/2)
  env[a]=mod,ema,opt,sch
 return env
def load(p,env,device):
 d=independent_read(p)
 assert d['code_sha']==sha(P(__file__)) and d['used_train_sha']==sha(DATA)
 for a,(m,e,o,s) in env.items():
  v=d['branches'][a];m.load_state_dict(v['net']);e.load_state_dict(v['ema']);o.load_state_dict(v['opt']);s.load_state_dict(v['scheduler'])
 torch.set_rng_state(d['rng']['cpu']);np.random.set_state(d['rng']['np']);random.setstate(d['rng']['py'])
 if device=='cuda':torch.cuda.set_rng_state_all(d['rng']['cuda'])
 return d['order'],d['updates']
def native(head,env,cache,metas,more=False):
 # Reuse official SOLO postprocess: class scores, maskness, matrix NMS, native mask-to-box.
 ret={};head.num_classes=head.cls_out_channels=12
 for a,(mod,ema,_,_) in env.items():
  with torch.no_grad():
   k,c,b=ema(cache)
   results=head.get_results(k,c,b,metas);rows=[]
   for mm,rr in zip(metas,results):
    masks=rr.masks;row=[]
    for si in range(len(rr.scores)):
     mat=masks[si].bool();yy=torch.where(mat.any(1))[0];xx=torch.where(mat.any(0))[0]
     if xx.numel()==0:continue
     row.append([int(rr.labels[si]),float(rr.scores[si]),int(xx.min()),int(yy.min()),1+int(xx.max()),1+int(yy.max())])
    rows.append(row)
   ret[a]=rows
 return ret
def learn(model,env,row,anns,device,do_native=False):
 t0=time.monotonic();x,labs,metas=prep([R/'datasets/Train2000/visible'/r['file_name'] for r in row],device)
 cache=encode(model,x);t=[targets(anns[r['id']],m,l,device) for r,m,l in zip(row,metas,labs)]
 res={};ts=[e[0] for e in t]
 for a,(m,e,o,s) in env.items():
  o.zero_grad(set_to_none=True);loss,tri=obj(m(cache),ts,a);assert torch.isfinite(loss)
  loss.backward();gr={k:float(p.grad.norm()) for k,p in m.named_parameters()}; assert all(math.isfinite(v) for v in gr.values())
  torch.nn.utils.clip_grad_norm_(m.parameters(),35,error_if_nonfinite=True);o.step();s.step()
  with torch.no_grad():
   for q,v in zip(e.parameters(),m.parameters()):q.lerp_(v,.1)
  res[a]=dict(loss=tri,grad=gr,lr=o.param_groups[0]['lr'])
 native_counts=None
 if do_native:
  with torch.no_grad(): native_counts={a:[len(v) for v in rr] for a,rr in native(model.mask_head,env,cache,metas).items()}
 pairs=[v for tt in ts for rr in tt for v in rr[-1]]
 meter=dict(rgb_images=[r['file_name'] for r in row],original_gt=sum(map(len,[anns[r['id']] for r in row])),positive_grid_sites=sum(map(len,ts)),overlaps=sum(e[1] for e in t),seconds=time.monotonic()-t0,arms=res,native_counts=native_counts)
 if do_native:meter.update(n_pair_edges=sum(len(v[2]) for v in pairs),n_sham_changed=sum(int((v[2]!=v[3]).sum()) for v in pairs),max_sham_weight_sum_error=max((float((v[2].sum()-v[3].sum()).abs()) for v in pairs),default=0))
 return meter
def write(p,x):
 with open(p,'x') as f:json.dump(x,f,allow_nan=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['verify','cold','resume','train','export']);ap.add_argument('--load',type=P);ap.add_argument('--out',type=P,default=OUT/'cold-v1');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=ap.parse_args()
 torch.set_num_threads(1);cv2.setNumThreads(1)
 if a.action=='verify':
  d=independent_read(a.load);print(json.dumps(dict(sha256=sha(a.load),updates=d['updates'],cursor=d['cursor'],optimizer_states={arm:len(z['opt']['state']) for arm,z in d['branches'].items()},LR={arm:z['scheduler']['_last_lr'] for arm,z in d['branches'].items()})));return
 if a.device=='cuda' and (not os.environ.get('MMD_QUEUE_RUN_TOKEN') or not os.environ.get('INVOCATION_ID') or 'mmd-training-queue.service' not in P('/proc/self/cgroup').read_text()): raise RuntimeError('CUDA is R5-only')
 random.seed(46);np.random.seed(46);torch.manual_seed(46);a.out.mkdir(parents=True,exist_ok=True)
 model=boot().to(a.device); env=start(model,a.device);order=np.random.default_rng(46).permutation(1400).tolist();step=0
 frozen_f12=copy.deepcopy(env['O'][1]) if a.action=='export' else None
 if a.load:order,step=load(a.load,env,a.device)
 if a.action=='export':
  assert a.load and step==700; a._checkpoint_sha=sha(a.load); env['F12']=(None,frozen_f12,None,None);export(model,env,a);return
 rows,anns=load_data();metrics=[]
 for i in range(step,{'cold':2,'resume':2,'train':700}[a.action]):
  r=learn(model,env,[rows[order[2*i]],rows[order[2*i+1]]],anns,a.device,a.action!='train' or i==0)
  r['step']=i+1;metrics.append(r)
  if a.device=='cuda':
   r['reserved']=torch.cuda.max_memory_reserved()
   if r['reserved']>7.6*2**30:raise RuntimeError('reserved memory target exceeded')
  with open(a.out/(a.action+'-progress.jsonl'),'a') as f:f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
  if (a.action=='cold' and i==0) or (a.action=='train' and (i+1 in [32,700] or (i+1)%100==0)):
   pp=a.out/('step-%04d.pt'%(i+1));rec=save(pp,env,order,i+1,a.device,None);write(pp.with_suffix('.json'),rec)
 if a.action in ('cold','resume'):
  print(json.dumps(dict(signature=signature(env),update=2,metrics=metrics)));return
 write(a.out/'training-complete.json',dict(updates=700,cursor=1400,model_hashes=signature(env)))
def export(model,env,args):
 manifest=(A/'h600-images.tsv').read_text().splitlines();assert len(manifest)==600 and len(set(v.split('\t')[0] for v in manifest))==600
 assert args.load and 'F12' in env and tuple(env) == ARMS+('F12',)
 for n,line in enumerate(manifest):
  stem,path,w,h,digest=line.split('\t');d=args.out/(stem+'.json.gz')
  if d.exists():
   with gzip.open(d,'rt') as f:z=json.load(f)
   assert z['stem']==stem and z['input_sha']==digest and z['checkpoint_sha']==args._checkpoint_sha and set(z['arms'])==set(env);continue
  assert sha(path)==digest
  with torch.no_grad():
   x,_,metas=prep([path],args.device);cache=encode(model,x);ret=native(model.mask_head,env,cache,metas)
  result={'stem':stem,'size':[int(w),int(h)],'input_sha':digest,'checkpoint_sha':args._checkpoint_sha,'arms':{k:v[0] for k,v in ret.items()}}
  temp=d.with_suffix('.pending')
  with open(temp,'xb') as f:f.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),1,mtime=0));f.flush();os.fsync(f.fileno())
  with gzip.open(temp,'rt') as f:assert json.load(f)==result
  os.replace(temp,d)
 write(args.out/'export-complete.json',dict(images=600,checkpoint=args._checkpoint_sha))
if __name__=='__main__':main()
