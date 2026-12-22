"""Native CornerNet class/offset adaptation and real vs matched wrong same-class corner association."""
from pathlib import Path as P
import sys,os,time,json,gzip,hashlib,copy,math,random,argparse,collections,subprocess,tempfile
import torch,cv2,numpy as np
from torch import nn
from torch.nn import functional as F
from inventory import R,D,CTR,data,sh,unambiguous,matching,endpoints
SRC=CTR/'source';sys.path.insert(0,str(SRC));import infer as legacy
STEPS=2100; KEYS=('H','S','T');MAP=legacy.MAPPING
def boot():
 t,net,pools=legacy.setup();return net.requires_grad_(False).eval()
class Common(nn.Module):
 def __init__(self,n):
  super().__init__()
  for loc in ('tl','br'):
   head=copy.deepcopy(getattr(n,loc+'_heats')[-1]); orig=head[-1];conv=nn.Conv2d(256,12,1); nn.init.normal_(conv.weight,0,.01);nn.init.constant_(conv.bias,-2.19)
   with torch.no_grad():
    for i,j in MAP.items():conv.weight[j].copy_(orig.weight[i]);conv.bias[j].copy_(orig.bias[i])
   head[-1]=conv;setattr(self,loc+'_heat',head);setattr(self,loc+'_off',copy.deepcopy(getattr(n,loc+'_offs')[-1]))
  self.requires_grad_(True)
 def forward(self,c):tl,br=c;return self.tl_heat(tl),self.br_heat(br),self.tl_off(tl),self.br_off(br)
class Tags(nn.Module):
 def __init__(self,n):
  super().__init__();self.tl=copy.deepcopy(n.tl_tags[-1]);self.br=copy.deepcopy(n.br_tags[-1]);self.requires_grad_(True)
 def forward(self,c):return self.tl(c[0]),self.br(c[1])
def dataset():
 assert sh(data)=='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694';d=json.loads(data.read_bytes());u=collections.defaultdict(list)
 for a in d['annotations']:u[a['image_id']].append(a)
 return d['images'],u
def prepare(paths,dev):
 xs=[];ms=[]
 for p in paths:
  im=cv2.imread(str(p));x,m=legacy.prep(torch,im,'cpu');xs.append(x);ms.append(m)
 # Group by native canvas size within batch; prevent shape-padding from changing corner pooling or heatmap normalization.
 return xs,ms
@torch.no_grad()
def encode(n,xs,dev):
 groups=collections.defaultdict(list);out=[None]*len(xs)
 for i,x in enumerate(xs):groups[x.shape[-2:]].append(i)
 for _,inds in groups.items():
  inp=torch.cat([xs[i] for i in inds]).to(dev);hg=n.hg(inp)[-1];tl=n.tl_modules[-1](hg);br=n.br_modules[-1](hg)
  for j,i in enumerate(inds):out[i]=(tl[j:j+1],br[j:j+1])
 return out
def gaussian(heat,y,x,bw,bh):
 # Original CornerNet/CenterNet Gaussian neighborhood, overlap .7. Only target centers have value 1.
 v=.7; radii=[((bw+bh)+math.sqrt(max(0.,(bw+bh)**2-4*bw*bh*(1-v)/(1+v))))/2,
 (2*(bw+bh)+math.sqrt(max(0.,4*(bw+bh)**2-16*bw*bh*(1-v))))/2,
 (-2*v*(bw+bh)+math.sqrt(max(0.,4*v*v*(bw+bh)**2-16*v*(v-1)*bw*bh)))/2]
 r=max(0,int(min(radii)));h,w=heat.shape;yy,xx=np.mgrid[max(0,y-r):min(h,y+r+1),max(0,x-r):min(w,x+r+1)]
 sl=(slice(max(0,y-r),min(h,y+r+1)),slice(max(0,x-r),min(w,x+r+1)))
 heat[sl]=np.maximum(heat[sl],np.exp(-((yy-y)**2+(xx-x)**2)/(2*((2*r+1)/6)**2)).astype(np.float32))
def target(raw,m,dev):
 oh=(m[0]+1)//8; ow=(m[1]+1)//8; tg=np.zeros((2,12,oh,ow),np.float32); rr=[];offloc=[{},{}]
 for a in sorted(raw,key=lambda t:t['id']):
  if a.get('iscrowd'):continue
  z=endpoints(a['bbox'],m);x,y,xx,yy=z;cl=a['category_id']
  if xx<=x or yy<=y:continue
  rr.append((cl,z)); 
  for side,(sx,sy) in enumerate(((x,y),(xx,yy))):
   xx0=int(sx);yy0=int(sy);gaussian(tg[side,cl],yy0,xx0,xx-x,yy-y)
   offloc[side].setdefault((yy0,xx0),[]).append((sx-xx0,sy-yy0))
 rr=unambiguous(rr);pp,_,_=matching(rr);perm=np.arange(len(rr))
 for i,j in pp:perm[i],perm[j]=perm[j],perm[i]
 def cv(v,dtype):return torch.as_tensor(v,dtype=dtype,device=dev)
 tags=[]
 for i in (0,2):
  tags.append(cv([int(x[1][i+1])*ow+int(x[1][i]) for x in rr],torch.long))
 of=[]
 for sites in offloc:
  of.append((cv([y*ow+x for y,x in sites],torch.long),cv([np.mean(v,axis=0).tolist() for v in sites.values()],torch.float32).reshape(-1,2)))
 return cv(tg,torch.float32),of,tags,cv(perm,torch.long),len(pp),len(rr)
def heatloss(c,t):
 p=c.sigmoid().clamp(.0001,.9999);pos=(t==1);neg=~pos
 return -(p.log()*(1-p).square()*pos+(1-p).log()*p.square()*(1-t).pow(4)*neg).sum()/pos.sum().clamp_min(1)
def common_loss(m,cs,targets):
 loss=[];hscore=[];oscore=[]
 for c,(tg,of,tags,perm,nps,nrr) in zip(cs,targets):
  tl,br,a,b=m(c);he=heatloss(tl[0],tg[0])+heatloss(br[0],tg[1]);ofv=a.sum()*0
  for o,(inds,fr) in zip((a,b),of):
   if len(inds):ofv+=F.smooth_l1_loss(o[0].flatten(1).T[inds],fr,reduction='sum')/len(inds)
  loss.append(he+ofv);hscore.append(float(he.detach()));oscore.append(float(ofv.detach()))
 return torch.stack(loss).mean(),dict(heat=np.mean(hscore),offset=np.mean(oscore))
def tagloss(m,cs,targets,kind):
 terms=[];sus=[];pairs=0;units=0
 for c,(_,of,ts,perm,nps,nrr) in zip(cs,targets):
  x,y=m(c);ti,bi=ts;i=x.flatten()[ti];j=y.flatten()[bi]
  if kind=='S':j=j[perm]
  if not nrr:terms.append((x.sum()+y.sum())*0.);continue
  mean=(i+j)/2;pull=((i-mean).square()+(j-mean).square()).mean()
  if nrr>1:
   ix=torch.triu_indices(nrr,nrr,offset=1,device=i.device);push=(1-(mean[ix[0]]-mean[ix[1]]).abs()).relu().mean()
  else:push=mean.sum()*0
  terms.append(.1*(pull+push));sus.append([float(pull.detach()),float(push.detach())]);pairs+=nps;units+=nrr
 return torch.stack(terms).mean(),dict(pull_push=np.mean(sus,axis=0).tolist() if sus else [0,0],swappable=nps if len(cs)==1 else pairs,unambiguous=units)
def native(n,h,tag,cs,metas):
 out=[]
 for c,m in zip(cs,metas):
  hl,hr,ol,orr=h(c);tl,tr=tag(c);z=n._decode(hl,hr,tl,tr,ol,orr,K=20,kernel=3,num_dets=100,ae_threshold=.5)[0].detach().cpu().numpy()
  z=z[z[:,4]>-1].copy();ph,pw,nh,nw,top,left,hh,ww=m
  z[:,0:4:2]=np.clip(z[:,0:4:2]/np.float32(((pw+1)//8)/pw)-left,0,nw)*ww/nw
  z[:,1:4:2]=np.clip(z[:,1:4:2]/np.float32(((ph+1)//8)/ph)-top,0,nh)*hh/nh
  rr=[]
  for cl in range(12):
   b,k=legacy.soft_nms(z[z[:,7]==cl][:,:5])
   for x,y,xx,yy,sc in b[:k]:
    if xx>x and yy>y and sc>=.001:rr.append([cl,float(sc),float(x),float(y),float(xx),float(yy)])
  out.append(sorted(rr,key=lambda a:-a[1])[:100])
 return out
def init(n,dev):
 h=Common(n).to(dev);t=Tags(n).to(dev);ini=copy.deepcopy(h).requires_grad_(False);orig=copy.deepcopy(t).requires_grad_(False);bank={}
 for k,mod in [('H',h),('S',copy.deepcopy(t)),('T',t)]:
  opt=torch.optim.AdamW(mod.parameters(),lr=1e-4,weight_decay=.01,foreach=False);sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda j:.1+.9*(1+math.cos(math.pi*min(j,STEPS)/STEPS))/2)
  bank[k]=(mod,copy.deepcopy(mod).requires_grad_(False),opt,sch)
 return ini,orig,bank
def train_step(n,b,ini,orig,rows,ann,dev,diag):
 paths=[R/'datasets/Train2000/visible'/z['file_name'] for z in rows];ta=time.monotonic();xs,metas=prepare(paths,dev);cs=encode(n,xs,dev);tg=[target(ann[r['id']],m,dev) for m,r in zip(metas,rows)];report={}
 for k,(mod,e,opt,sch) in b.items():
  opt.zero_grad(set_to_none=True);loss,stats=common_loss(mod,cs,tg) if k=='H' else tagloss(mod,cs,tg,k);assert torch.isfinite(loss);loss.backward();gr=float(torch.nn.utils.clip_grad_norm_(mod.parameters(),35,error_if_nonfinite=True));opt.step();sch.step()
  with torch.no_grad():
   for q,v in zip(e.parameters(),mod.parameters()):q.lerp_(v,.1)
  report[k]=dict(loss=float(loss.detach()),stats=stats,grad_norm=gr,lr=sch.get_last_lr()[0])
 if diag:
  with torch.no_grad():report['native']={k:[len(v) for v in native(n,hh,tt,cs,metas)] for k,hh,tt in [('F12',ini,orig),('O',b['H'][1],orig),('S',b['H'][1],b['S'][1]),('T',b['H'][1],b['T'][1])]}
 return dict(paths=[r['file_name'] for r in rows],arms=report,seconds=time.monotonic()-ta)
def mkorder():
 g=np.random.default_rng(46);return np.concatenate([g.permutation(1400) for _ in range(3)]).tolist()
def pars(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def sig(b):return {k:[pars(m),pars(e)] for k,(m,e,_,_) in b.items()}
def write(p,x):
 with p.open('x') as f:json.dump(x,f,allow_nan=False);f.flush();os.fsync(f.fileno())
def read(p):
 d=torch.load(p,weights_only=False,map_location='cpu');assert d['bind']=='corner-tag-v1' and d['donor']==legacy.CK_SHA and d['program']==sh(P(__file__)) and d['targets']==sh(P(__file__).parent/'inventory.py')
 assert d['order']==mkorder() and d['cursor']==2*d['step'] and tuple(d['banks'])==KEYS and set(d['rng'])=={'py','np','cpu','cuda'}
 for k,v in d['banks'].items():
  assert set(v['model'])==set(v['ema']) and all(torch.isfinite(t).all() for t in itertools_chain(v['model'].values(),v['ema'].values()))
  assert v['scheduler']['last_epoch']==d['step'] and len(v['opt']['state']) and all(int(s['step'])==d['step'] for s in v['opt']['state'].values())
 return d
def itertools_chain(a,b):yield from a;yield from b
def save(p,b,step,order,dev):
 assert not p.exists();tmp=p.with_suffix('.'+str(os.getpid())+'.pending')
 s=dict(bind='corner-tag-v1',donor=legacy.CK_SHA,program=sh(P(__file__)),targets=sh(P(__file__).parent/'inventory.py'),step=step,cursor=step*2,order=order,banks={k:dict(model=m.state_dict(),ema=e.state_dict(),opt=o.state_dict(),scheduler=g.state_dict()) for k,(m,e,o,g) in b.items()},rng=dict(cpu=torch.get_rng_state(),np=np.random.get_state(),py=random.getstate(),cuda=torch.cuda.get_rng_state_all() if dev=='cuda' else []))
 with tmp.open('xb') as f:torch.save(s,f);f.flush();os.fsync(f.fileno())
 z=json.loads(subprocess.run([sys.executable,'-Bu',str(P(__file__).resolve()),'verify','--load',str(tmp)],check=True,stdout=subprocess.PIPE,text=True).stdout.strip().splitlines()[-1]);assert z['sha']==sh(tmp) and z['step']==step
 os.replace(tmp,p);fd=os.open(p.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd);write(p.with_suffix('.json'),z);return z
def load(p,b,dev):
 d=read(p)
 for k,(m,e,o,s) in b.items():
  v=d['banks'][k];m.load_state_dict(v['model']);e.load_state_dict(v['ema']);o.load_state_dict(v['opt']);s.load_state_dict(v['scheduler'])
 random.setstate(d['rng']['py']);np.random.set_state(d['rng']['np']);torch.set_rng_state(d['rng']['cpu'])
 if dev=='cuda':torch.cuda.set_rng_state_all(d['rng']['cuda'])
 return d['step'],d['order']
def blind(n,ini,orig,b,out,checkpoint,dev):
 manifest=R/'runs/research/astra-r9-solov2-r50-native-mask-h600-20261221a/h600-images.tsv';assert sh(manifest)=='29e19737efd1f8e7098f60062e8a6b5ab7d7f2c9ce02ec3c4cbfafe952720616';rs=[v.split('\t') for v in manifest.read_text().splitlines()];assert len(rs)==600
 for stem,path,ww,hh,dig in rs:
  p=out/(stem+'.json.gz')
  if p.exists():
   z=json.loads(gzip.decompress(p.read_bytes()));assert z['checkpoint_sha']==checkpoint and z['input_sha']==dig and set(z['arms'])=={'F12','O','S','T'};continue
  assert sh(P(path))==dig
  with torch.no_grad():
   xs,me=prepare([path],dev);cs=encode(n,xs,dev);arms={nm:native(n,hs,ts,cs,me)[0] for nm,hs,ts in [('F12',ini,orig),('O',b['H'][1],orig),('S',b['H'][1],b['S'][1]),('T',b['H'][1],b['T'][1])]}
  z=dict(stem=stem,size=[int(ww),int(hh)],checkpoint_sha=checkpoint,input_sha=dig,arms=arms)
  tmp=p.with_suffix('.'+str(os.getpid())+'.pending')
  with tmp.open('xb') as f:f.write(gzip.compress(json.dumps(z,allow_nan=False).encode(),1,mtime=0));f.flush();os.fsync(f.fileno())
  assert json.loads(gzip.decompress(tmp.read_bytes()))==z;os.replace(tmp,p)
 write(out/'export-complete.json',dict(outcome='COMPLETE',images=600,checkpoint=checkpoint))
def run():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['cpu','resume-cpu','verify','train','export']);ap.add_argument('--device',choices=['cuda','cpu'],default='cpu');ap.add_argument('--load',type=P);ap.add_argument('--out',type=P);a=ap.parse_args();cv2.setNumThreads(1);torch.set_num_threads(1)
 if a.action=='verify':
  z=read(a.load);print(json.dumps(dict(sha=sh(a.load),step=z['step'],cursor=z['cursor'],optimizers={k:len(v['opt']['state']) for k,v in z['banks'].items()})));return
 if a.device=='cuda':
  assert os.environ.get('MMD_QUEUE_RUN_TOKEN') and os.environ.get('INVOCATION_ID') and 'mmd-training-queue.service' in P('/proc/self/cgroup').read_text()
  p=os.fstat(int(os.environ['MMD_GPU_LOCK_FD']));q=(R/'runs/ops/mmd-next-stage-20261209.gpu.lock').stat();assert (p.st_dev,p.st_ino)==(q.st_dev,q.st_ino)
 a.out.mkdir(exist_ok=True,parents=True);random.seed(46);np.random.seed(46);torch.manual_seed(46);n=boot().to(a.device);ini,orig,b=init(n,a.device);order=mkorder();step=0
 if a.load:step,order=load(a.load,b,a.device)
 if a.action=='export':
  assert step==STEPS;blind(n,ini,orig,b,a.out,sh(a.load),a.device);return
 full,ann=dataset();ta=time.monotonic();stop=2 if a.action in ('cpu','resume-cpu') else STEPS
 for j in range(step,stop):
  curr=train_step(n,b,ini,orig,[full[i] for i in order[2*j:2*j+2]],ann,a.device,a.action!='train' or j==0);curr['step']=j+1
  if a.device=='cuda':
   curr['reserved']=torch.cuda.max_memory_reserved();assert curr['reserved']<7.6*2**30
  with (a.out/(a.action+'-steps.jsonl')).open('a') as f:f.write(json.dumps(curr,allow_nan=False)+'\n');f.flush()
  if (a.action=='cpu' and j==0) or (a.action=='train' and (j+1==32 or (j+1)%350==0)):
   p=a.out/('step-%04d.pt'%(j+1));save(p,b,j+1,order,a.device)
   if j+1==32:
    sig1=sig(b);j2,o2=load(p,b,a.device);assert sig1==sig(b) and j2==32 and order==o2
    hist=[json.loads(v) for v in (a.out/'train-steps.jsonl').read_text().splitlines()][-32:];rate=np.mean([v['seconds'] for v in hist[1:]])
    est=time.monotonic()-ta+(STEPS-32)*rate+150;write(a.out/'first32.json',dict(rate=float(rate),projection_seconds=float(est),restored=True,cuda_reserved=max(v['reserved'] for v in hist)))
    if est>1800:raise RuntimeError('cost extension needed, preserved step32')
 if a.action=='train':write(a.out/'train-complete.json',dict(outcome='COMPLETE',updates=STEPS,images=STEPS*2,signature=sig(b)))
 else:print(json.dumps(dict(signature=sig(b),update=stop,step=curr)))
if __name__=='__main__':run()
