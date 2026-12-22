"""Retina FreeAnchor detector adaptation: frozen extractor, independent actual 12-way class/box output heads."""
from cold import P,R,N,build,inputs,tower,torch,nn,np,cv2,sha,box_iou
import argparse,collections,copy,gzip,hashlib,json,math,os,random,subprocess,sys,time
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss
sh=sha;KEYS=('H','S','T');STEPS=2100;DONOR='0f67375f376bbe3ef82d83bd95f8af3c33b8c69ca160e65e65d853052dc89060'
def dataset():
 path=R/'runs/data/mmd-r11-coco/train.json';assert sh(path)=='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
 a=json.loads(path.read_bytes());groups=collections.defaultdict(list)
 for y in a['annotations']:groups[y['image_id']].append(y)
 return a['images'],groups
def boot():
 m,_=build();m.eval().requires_grad_(False);return m
class Output(nn.Module):
 def __init__(self,h):
  super().__init__();self.cls=copy.deepcopy(h.retina_cls);self.reg=copy.deepcopy(h.retina_reg);self.requires_grad_(True)
 def forward(self,c,r):return [self.cls(x) for x in c],[self.reg(x) for x in r]
def init(m,dev):
 base=Output(m.bbox_head);bank={}
 for k in KEYS:
  h=copy.deepcopy(base);o=torch.optim.AdamW(h.parameters(),lr=1e-4,weight_decay=.01,foreach=False);s=torch.optim.lr_scheduler.LambdaLR(o,lambda j:.1+.9*(1+math.cos(math.pi*min(j,STEPS)/STEPS))/2)
  bank[k]=(h,copy.deepcopy(h).requires_grad_(False),o,s)
 return base.requires_grad_(False),None,bank
def prepare(rows,ann,dev):
 from mmdet.structures import DetDataSample
 ins=[];samples=[]
 for r in rows:
  x,gt=inputs(r,ann.get(r.get('id'),[]));h,w=x.shape[-2:];H,W=r['height'],r['width']
  sm=DetDataSample(metainfo=dict(img_id=r.get('id',-1),ori_shape=(H,W),img_shape=(h,w),scale_factor=(w/W,h/H),flip=False,flip_direction=None));sm.gt_instances=gt;ins.append(x);samples.append(sm)
 return dict(inputs=ins,data_samples=samples)
@torch.no_grad()
def encode(m,raw):
 batch=m.data_preprocessor(raw,False); feat=m.extract_feat(batch['inputs']);h=m.bbox_head
 return ([tower(h.cls_convs,v) for v in feat],[tower(h.reg_convs,v) for v in feat]),batch['data_samples']
def fold(cls,box):return torch.cat([v.permute(0,2,3,1).reshape(v.size(0),-1,12) for v in cls],1).float(),torch.cat([v.permute(0,2,3,1).reshape(v.size(0),-1,4) for v in box],1).float()
@torch.no_grad()
def assign(h,sizes,samples,dev):
 pri=h.prior_generator.grid_priors(sizes,device=dev);a=torch.cat(pri);bag=[]
 for s in samples:
  gt=s.gt_instances.bboxes; label=s.gt_instances.labels
  if not len(gt):bag.append((gt,label,None,None,None,None,None,None));continue
  q=box_iou(gt,a); sim,idx=q.topk(50,dim=1,sorted=False);order=sim.argsort(dim=1,stable=True);sw=order.gather(1,(torch.arange(50,device=dev)^1).expand_as(order)).gather(1,order.argsort(1))
  chosen=a[idx];target=h.bbox_coder.encode(chosen,gt[:,None].expand_as(chosen))
  # H is ordinary *geometric* MaxIoU matching, not a second copy of ordinary FreeAnchor T, using exact configured MMDet MaxIoU assigner.
  from mmengine.structures import InstanceData
  asn=h.assigner.assign(InstanceData(priors=a),s.gt_instances);ids=asn.gt_inds
  pos=ids>0; hard_targets=h.bbox_coder.encode(a[pos],gt[ids[pos]-1]) if pos.any() else a[:0]
  valid=h.prior_generator.valid_flags(sizes,s.metainfo['pad_shape'],device=dev)
  bag.append((gt,label,idx,sw,target,ids,hard_targets,torch.cat(valid)))
 return a,bag
def parts(h,m,feats,static,arm):
 a,bags=static;c,b=m(*feats);cls,box=fold(c,b);posloss=0.;negloss=0.;netpos=0;hardcount=0
 for i,(gt,l,ix,swap,target,ids,hardtarget,valid) in enumerate(bags):
  logit=cls[i];bx=box[i];p=logit.sigmoid()
  if arm=='H':
   ids=torch.zeros(len(a),device=a.device,dtype=torch.long) if ids is None else ids
   valid=torch.ones_like(ids,dtype=torch.bool) if valid is None else valid
   pos=(ids>0)&valid;keep=(ids>=0)&valid;yt=torch.zeros_like(logit)
   if pos.any():yt[pos,l[ids[pos]-1]]=1
   negloss=negloss+sigmoid_focal_loss(logit[keep],yt[keep],alpha=.25,gamma=2.,reduction='sum')
   if pos.any():posloss=posloss+h.loss_bbox(bx[pos],h.bbox_coder.encode(a[pos],gt[ids[pos]-1]),reduction_override='sum')
   else:posloss=posloss+bx.sum()*0
   hardcount+=int(pos.sum());continue
  with torch.no_grad():
   bp=torch.zeros_like(p)
   if len(gt):
    xy=h.bbox_coder.decode(a,bx);qi=box_iou(gt,xy);t1=h.bbox_thr; mx=qi.amax(1,keepdim=True).clamp_min(t1+1e-12);vals=((qi-t1)/(mx-t1)).clamp_(0,1)
    for cat in l.unique():bp[:,cat]=vals[l==cat].amax(0)
  negloss=negloss+h.negative_bag_loss(p,bp).sum()
  if len(gt):
   ps=p[ix].gather(2,l[:,None,None].expand(-1,50,1)).squeeze(-1);regprob=torch.exp(-h.loss_bbox(bx[ix],target,reduction_override='none').sum(-1));pr=regprob if arm=='T' else regprob.gather(1,swap)
   posloss=posloss+h.positive_bag_loss(ps,pr).sum();netpos+=len(gt)
  else:posloss=posloss+bx.sum()*0
 if arm=='H':return (posloss+negloss)/max(hardcount,1),hardcount
 return posloss/max(1,netpos)+negloss/max(1,netpos*50),netpos
def native(h,m,feats,samples):
 cs,bs=m(*feats); cfg=copy.deepcopy(h.test_cfg);cfg.score_thr=.001;cfg.max_per_img=300;cfg.nms.iou_threshold=.70
 pr=h.predict_by_feat(cs,bs,batch_img_metas=[s.metainfo for s in samples],cfg=cfg,rescale=True)
 return [[[int(k),float(sc),*map(float,bb)] for bb,k,sc in zip(r.bboxes.tolist(),r.labels.tolist(),r.scores.tolist())] for r in pr]
def train_step(n,b,ini,orig,rows,ann,dev,diag):
 t=time.monotonic();f,s=encode(n,prepare(rows,ann,dev));shapes=[v.shape[-2:] for v in f[0]]; A=assign(n.bbox_head,shapes,s,dev);report={}
 for k,(mod,ema,opt,sch) in b.items():
  opt.zero_grad(set_to_none=True);loss,count=parts(n.bbox_head,mod,f,A,k);assert torch.isfinite(loss);loss.backward();gr=float(torch.nn.utils.clip_grad_norm_(mod.parameters(),35,error_if_nonfinite=True));opt.step();sch.step()
  with torch.no_grad():
   for q,v in zip(ema.parameters(),mod.parameters()):q.lerp_(v,.1)
  report[k]=dict(loss=float(loss.detach()),grad_norm=gr,supervised=count,lr=sch.get_last_lr()[0])
 if diag:
  with torch.no_grad():report['native']={k:[len(v) for v in native(n.bbox_head,x,f,s)] for k,x in [('F12',ini),('O',b['H'][1]),('S',b['S'][1]),('T',b['T'][1])]}
 return dict(paths=[r['file_name'] for r in rows],arms=report,seconds=time.monotonic()-t)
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
 d=torch.load(p,weights_only=False,map_location='cpu');assert d['bind']=='freeanchor-v1' and d['donor']==DONOR and d['program']==sh(P(__file__)) and d['targets']==sh(P(__file__).parent/'cold.py')
 assert d['order']==mkorder() and d['cursor']==2*d['step'] and tuple(d['banks'])==KEYS and set(d['rng'])=={'py','np','cpu','cuda'}
 for k,v in d['banks'].items():
  assert set(v['model'])==set(v['ema']) and all(torch.isfinite(t).all() for t in itertools_chain(v['model'].values(),v['ema'].values()))
  assert v['scheduler']['last_epoch']==d['step'] and len(v['opt']['state']) and all(int(s['step'])==d['step'] for s in v['opt']['state'].values())
 return d
def itertools_chain(a,b):yield from a;yield from b
def save(p,b,step,order,dev):
 assert not p.exists();tmp=p.with_suffix('.'+str(os.getpid())+'.pending')
 s=dict(bind='freeanchor-v1',donor=DONOR,program=sh(P(__file__)),targets=sh(P(__file__).parent/'cold.py'),step=step,cursor=step*2,order=order,banks={k:dict(model=m.state_dict(),ema=e.state_dict(),opt=o.state_dict(),scheduler=g.state_dict()) for k,(m,e,o,g) in b.items()},rng=dict(cpu=torch.get_rng_state(),np=np.random.get_state(),py=random.getstate(),cuda=torch.cuda.get_rng_state_all() if dev=='cuda' else []))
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
   fake=dict(id=-1,file_name=path,width=int(ww),height=int(hh));feat,samples=encode(n,prepare([fake],{},dev));arms={nm:native(n.bbox_head,model,feat,samples)[0] for nm,model in [('F12',ini),('O',b['H'][1]),('S',b['S'][1]),('T',b['T'][1])]}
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
