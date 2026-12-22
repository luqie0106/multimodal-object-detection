"""N1 exact night contract: frozen legacy FreeAnchor mechanisms, new deep optimization."""
import argparse, collections, contextlib, gzip, hashlib, json, math, os, random
import shutil, signal, subprocess, sys, time, uuid
from pathlib import Path

H=Path.home(); R=H/'projects/mmd'; SSD=H/'.local/share/mmd-q-ssd-20261221'
D=SSD/'cli-night-1222/n1-freeanchor'; OLD=SSD/'truncation-1222/freeanchor'
PY=H/'miniconda3/envs/fusion/bin/python'
STEPS=8400; ARMS=('T','C','H','S'); CAP=int(7.6*(1<<30)); RESERVE=10*(1<<30)
DP='0f67375f376bbe3ef82d83bd95f8af3c33b8c69ca160e65e65d853052dc89060'
PARENT='f5bed8c7aabbe59d922483ca91846954d43ef3b0e4981e9f11c7e631e9607983'
IMAGE_MANIFEST='29e19737efd1f8e7098f60062e8a6b5ab7d7f2c9ce02ec3c4cbfafe952720616'
DATALOCK='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
CLS=("person","boat","animal","seat","sign","bicycle","car","ball","light","garbage can","uav","tricycle")
SOURCES={'cold.py':'baf52fc54802a060827d17d6e5b02b31acdea594d49c849630486a0a5af4b8fb','train.py':'4828c7a8792254a5b8f3a086f47da3df741be696f23544957ffd582c9eaa5e99'}
SECTIONS=(('last',1e-4),('tower',5e-5),('deep',1e-5))
stop_requested=False

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for v in iter(lambda:f.read(1<<20),b''):h.update(v)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,(p,h);return p
def read(p):return json.loads(Path(p).read_bytes())
def content(v):return (json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def fsdir(p):
 fd=os.open(p,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def emit(p,v,binary=False):
 b=v if binary else content(v)
 if p.exists():
  assert p.read_bytes()==b,p
  return sha(p)
 p.parent.mkdir(parents=True,exist_ok=True); q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.pending')
 with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 os.link(q,p);q.unlink();fsdir(p.parent)
 return sha(p)
def append(p,obj):
 with p.open('a') as f:f.write(content(obj).decode());f.flush()
def ban(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  p=os.fsdecode(args[0]).replace('\\','/').lower()
  if 'test1000' in p: raise PermissionError('Test1000 out of scope')
sys.addaudithook(ban)
def safety(dev,fresh=False):
 assert Path(sys.executable)==PY and Path.cwd()==R
 if shutil.disk_usage(D).free < RESERVE+(512<<20):raise RuntimeError('research SSD 10 GiB reserve required')
 if dev=='cuda':
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('MMD_QUEUE_RUN_TOKEN') and os.environ.get('INVOCATION_ID')
  assert 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text()
  if fresh:
   p=os.fstat(int(os.environ['MMD_GPU_LOCK_FD']));q=(R/'runs/ops/mmd-next-stage-20261209.gpu.lock').stat()
   assert (p.st_dev,p.st_ino)==(q.st_dev,q.st_ino)
 else: assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
def load_lib():
 global L,torch,np
 for n,h in SOURCES.items():pin(OLD/'code'/n,h)
 sys.path.insert(0,str(OLD/'code'));import train as L
 assert Path(L.__file__).resolve()==OLD/'code/train.py'
 torch=L.torch;np=L.np
 torch.set_num_threads(1);L.cv2.setNumThreads(0)
def path_seed():
 random.seed(46);np.random.seed(46);torch.manual_seed(46)
def plan():
 g=np.random.default_rng(46);o=[];b=[]
 for _ in range(12):o.extend(g.permutation(1400).tolist());b.extend((g.random(1400)<.5).tolist())
 assert all(len(set(o[i:i+1400]))==1400 for i in range(0,16800,1400))
 return o,b,sha_bytes(content([o,b]))
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def schedule(i):
 return .1+.9*i/100 if i<100 else .1+.45*(1+math.cos(math.pi*min(1,(i-100)/(STEPS-100))))
def select(n,arm):
 last=('bbox_head.retina_cls.','bbox_head.retina_reg.')
 tower=('neck.','bbox_head.cls_convs.','bbox_head.reg_convs.')
 deep=('backbone.layer3.','backbone.layer4.')
 n.eval().requires_grad_(False)
 bn={id(p) for m in n.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for p in m.parameters(recurse=False)}
 q=collections.OrderedDict((k,[]) for k,_ in SECTIONS)
 for k,p in n.named_parameters():
  v='last' if k.startswith(last) else 'tower' if arm!='C' and k.startswith(tower) else 'deep' if arm!='C' and k.startswith(deep) else None
  if v is not None and id(p) not in bn:
   p.requires_grad_(True);q[v].append((k,p))
 assert len(q['last'])==4 and sum(p.numel() for _,p in q['last'])==331920
 assert (not q['tower'] and not q['deep']) if arm=='C' else (q['tower'] and q['deep'])
 assert not any(m.training for m in n.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
 return {k:q[k] for k in q if q[k]}
def hstate(things):
 h=hashlib.sha256()
 for k,t in sorted(things):
  h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def boot(arm,dev):
 n,_=L.build();n.eval()
 old=L.read(pin(OLD/'formal-e3/train/step-2100.pt',PARENT))
 assert old['step']==2100 and old['cursor']==4200 and old['donor']==DP
 bank=old['banks']['T']['ema'];assert set(bank)=={'cls.weight','cls.bias','reg.weight','reg.bias'}
 with torch.no_grad():
  n.bbox_head.retina_cls.load_state_dict({k[4:]:v for k,v in bank.items() if k.startswith('cls.')})
  n.bbox_head.retina_reg.load_state_dict({k[4:]:v for k,v in bank.items() if k.startswith('reg.')})
 base=hstate((k,t) for k,t in n.state_dict().items());parent_head=hstate(bank.items())
 n.to(dev); groups=select(n,arm); param={k:v for pairs in groups.values() for k,v in pairs}
 optimizer=torch.optim.AdamW([{'params':[t for _,t in a],'lr':dict(SECTIONS)[k],'family':k} for k,a in groups.items()],weight_decay=.01,foreach=False)
 sched=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
 ema={k:t.detach().clone() for k,t in param.items()}
 assert len(optimizer.state)==0 and all(t.dtype==torch.float32 for t in param.values())
 p=collections.defaultdict(list)
 for _,t in n.named_parameters():assert t.dtype==torch.float32
 for k,t in param.items():p[k.split('.')[0]].append(t.numel())
 return n,groups,param,ema,optimizer,sched,base,parent_head
def train_data():
 p=pin(R/'runs/data/mmd-r11-coco/train.json',DATALOCK); z=read(p)
 assert tuple(c['name'] for c in z['categories'])==CLS and len(z['images'])==1400
 assert len({a['id'] for a in z['images']})==1400 and all(0<=v['category_id']<12 for v in z['annotations'])
 a=collections.defaultdict(list)
 for v in z['annotations']:a[v['image_id']].append(v)
 return z['images'],a
def inputs(rows,anns,flip):
 q=L.prepare(rows,anns,None)
 for i,v in enumerate(flip):
  if not v:continue
  q['inputs'][i]=q['inputs'][i].flip(-1)
  sm=q['data_samples'][i];b=sm.gt_instances.bboxes
  w=q['inputs'][i].shape[-1];b[:,[0,2]]=w-b[:,[2,0]]
  sm.set_metainfo({'flip':True,'flip_direction':'horizontal'})
 return q
def encode(n,raw,mode):
 cm=torch.no_grad() if mode=='C' else contextlib.nullcontext()
 with cm:
  batch=n.data_preprocessor(raw,False)
  feat=n.extract_feat(batch['inputs']);h=n.bbox_head
  return ([L.tower(h.cls_convs,x) for x in feat],[L.tower(h.reg_convs,x) for x in feat]),batch['data_samples']
def heads(h):
 return lambda c,r:([h.retina_cls(x) for x in c],[h.retina_reg(x) for x in r])
def update(n,param,ema,o,s,rows,ann,flip,arm,diag):
 start=time.monotonic();o.zero_grad(set_to_none=True)
 f,sample=encode(n,inputs(rows,ann,flip),arm)
 hd=n.bbox_head;sh=[q.shape[-2:] for q in f[0]]
 static=L.assign(hd,sh,sample,next(iter(param.values())).device)
 actual='T' if arm=='C' else arm
 outcome={}
 if diag:
  with torch.no_grad():
   tl,tp=L.parts(hd,heads(hd),f,static,'T')
   sl,_=L.parts(hd,heads(hd),f,static,'S')
   co,rg=heads(hd)(*f); cl,bb=L.fold(co,rg)
   switched=0;bag_n=0
   for ii,(g,lab,j,sw,t,_,_,_) in enumerate(static[1]):
    if not len(g):continue
    ps=cl[ii][j].sigmoid().gather(2,lab[:,None,None].expand(-1,50,1)).squeeze(-1)
    v=torch.exp(-hd.loss_bbox(bb[ii][j],t,reduction_override='none').sum(-1));vs=v.gather(1,sw)
    assert torch.equal(vs.sort(1).values,v.sort(1).values)
    switched+=int(((ps*v).argmax(1)!=(ps*vs).argmax(1)).sum());bag_n+=len(g)
   outcome={'T_loss_same_input':float(tl),'S_loss_same_input':float(sl),'bag_objects':bag_n,'swapped_best':switched}
 loss,num=L.parts(hd,heads(hd),f,static,actual)
 assert torch.isfinite(loss).item() and loss.dtype==torch.float32
 loss.backward()
 gs=torch.nn.utils.clip_grad_norm_(list(param.values()),35,error_if_nonfinite=True)
 assert float(gs)>0 and all(t.grad is not None for t in param.values())
 checks=[n for n in ('bbox_head.retina_cls.weight','bbox_head.retina_reg.weight','neck.lateral_convs.0.conv.weight','backbone.layer3.0.conv1.weight','backbone.layer4.0.conv1.weight','bbox_head.cls_convs.0.conv.weight','bbox_head.reg_convs.0.conv.weight') if n in param]
 prior={k:param[k].detach().clone() for k in checks} if diag else {}
 o.step();s.step()
 with torch.no_grad():
  torch._foreach_lerp_(list(ema.values()),list(param.values()),.1)
  if diag:
   outcome['representative_tensor_deltas']={k:float((param[k]-v).abs().max()) for k,v in prior.items()}
   assert outcome['representative_tensor_deltas']['bbox_head.retina_cls.weight']>0
  if next(iter(param.values())).is_cuda:torch.cuda.synchronize()
 return dict(loss=float(loss.detach()),gradient_norm=float(gs),supervised=num,seconds=time.monotonic()-start,lr=s.get_last_lr(),fp32=True,**outcome)


def runner_fingerprint():
 return sha(Path(__file__))
def read_state(p,arm,mode):
 s=torch.load(p,weights_only=False,map_location='cpu')
 assert s['immutable']=={'program':runner_fingerprint(),'parent':PARENT,'donor':DP,'training_manifest':DATALOCK,'arm':arm,'mode':mode}
 j=s['step'];o,f,ps=plan();assert s['order']==o and s['flip']==f and s['plan']==ps and s['cursor']==j*2 and 1<=j<=STEPS
 assert set(s['rng'])=={'python','numpy','torch','cuda'}
 assert s['rng']['torch'].dtype==torch.uint8 and len(s['rng']['cuda'])==(0 if mode=='cpu' else 1)
 assert set(s['raw'])==set(s['ema']); groups=s['groups']
 assert tuple(groups)==(('last',) if arm=='C' else ('last','tower','deep'))
 assert [v['family'] for v in s['optimizer']['param_groups']]==list(groups)
 para=s['optimizer']['state'];ids=[i for g in s['optimizer']['param_groups'] for i in g['params']]
 names=[k for a in groups.values() for k in a]
 assert len(ids)==len(names)==len(s['raw'])==len(para) and set(names)==set(s['raw'])
 for i,k in zip(ids,names):
  a=s['raw'][k];b=s['ema'][k];v=para[i]
  assert a.dtype==b.dtype==torch.float32 and a.shape==b.shape and int(v['step'])==j
  for x in (a,b,v['exp_avg'],v['exp_avg_sq']):
   assert x.shape==a.shape and torch.isfinite(x).all().item(),k
 assert s['scheduler']['last_epoch']==j and s['scheduler']['_step_count']==j+1
 for g in s['optimizer']['param_groups']:
  peak=dict(SECTIONS)[g['family']]
  assert abs(g['lr']-schedule(j)*peak)<1e-15 and g['initial_lr']==peak and g['weight_decay']==.01
 assert (len(s['next_images'])==2 and s['next_flip']==f[2*j:2*j+2]) if j<STEPS else s['next_images']==[]
 return s
def state_report(p,arm,mode):
 s=read_state(p,arm,mode)
 return {'sha256':sha(p),'bytes':p.stat().st_size,'step':s['step'],'cursor':s['cursor'],'next_images':s['next_images'],'next_flip':s['next_flip'],
   'optimizer_states':len(s['optimizer']['state']),'group_tensors':{g:len(a) for g,a in s['groups'].items()},
   'raw':hstate(s['raw'].items()),'ema':hstate(s['ema'].items()),'parent_head':s['parent_head'],'model_before_train':s['model_before_train'],
   'mode':mode,'arm':arm,'program':runner_fingerprint(),'independent_cpu_read':True}
def checkpoint(path,arm,mode,j,param,groups,ema,optim,sch,base,parent_head,orders,flip,order_sha,image_records):
 name='step-%05d-%s'%(j,uuid.uuid4().hex[:9]);p=path/(name+'.pt');tmp=path/(name+'.pending')
 s={'version':1,'immutable':{'program':runner_fingerprint(),'parent':PARENT,'donor':DP,'training_manifest':DATALOCK,'arm':arm,'mode':mode},
 'step':j,'cursor':j*2,'next_images':[image_records[i]['id'] for i in orders[j*2:j*2+2]],'next_flip':flip[j*2:j*2+2],'order':orders,'flip':flip,'plan':order_sha,
 'raw':{k:t.detach() for k,t in param.items()},'ema':ema,'optimizer':optim.state_dict(),'scheduler':sch.state_dict(),
 'groups':{k:[n for n,_ in a] for k,a in groups.items()},'model_before_train':base,'parent_head':parent_head,
 'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if mode!='cpu' else []}}
 with tmp.open('xb') as f:torch.save(s,f);f.flush();os.fsync(f.fileno())
 e={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
 cmd=[str(PY),'-Bu',str(Path(__file__).resolve()),'verify','--arm',arm,'--mode',mode,'--load',str(tmp)]
 readback=json.loads(subprocess.check_output(cmd,text=True,env=e).strip().splitlines()[-1])
 assert readback['sha256']==sha(tmp) and readback['step']==j and readback['independent_cpu_read']
 os.link(tmp,p);tmp.unlink();fsdir(path)
 emit(path/(name+'.json'),{**readback,'checkpoint':p.name})
 return p,readback
def committed_R5(path,p,receipt,arm,phase):
    """Publish only a generation already independently reopened on CPU."""
    assert path==D/'formal'/arm/'train' and p.parent==path
    token=os.environ['MMD_QUEUE_RUN_TOKEN'];assert len(token)==32 and all(c in '0123456789abcdef' for c in token)
    assert p.stat().st_nlink==1 and p.stat().st_size==receipt['bytes'] and receipt['checkpoint']==p.name
    y={'outcome':'CHECKPOINT_COMMITTED','task_id':'dot-night-1222-n1-freeanchor-'+arm.lower(),
       'stage':arm+'-'+phase,'run_token':token,'checkpoint':p.name,'step':receipt['step'],
       'checkpoint_bytes':receipt['bytes'],'checkpoint_sha256':receipt['sha256']}
    suffix=phase+'-rolling.json';ptr=path/suffix;tmp=path/(suffix+'.'+token+'.pending')
    with tmp.open('xb') as f:f.write(content(y));f.flush();os.fsync(f.fileno())
    os.replace(tmp,ptr);fsdir(path)

def broker_resume(path):
    key='MMD_QUEUE_RESTART_CHECKPOINT'
    vals=[os.environ.get(k) for k in (key,key+'_SHA256','MMD_QUEUE_RESTART_STEP')]
    if not any(vals):return None
    assert all(vals)
    p=Path(vals[0]);assert p.parent==path and p.resolve()==p and p.suffix=='.pt'
    ref=read(p.with_suffix('.json'))
    assert sha(p)==ref['sha256']==vals[1] and ref['step']==int(vals[2]) and ref['checkpoint']==p.name
    return p,ref

def committed_fit(path,arm):
    """Read the latest atomic committed fit pointer, never scan an orphan generation."""
    p=path/'fit-rolling.json';k=read(p)
    assert p.resolve()==p and p.stat().st_nlink==1
    assert k['outcome']=='CHECKPOINT_COMMITTED' and k['task_id']=='dot-night-1222-n1-freeanchor-'+arm.lower() and k['stage']==arm+'-fit'
    token=k['run_token'];assert len(token)==32 and all(c in '0123456789abcdef' for c in token)
    q=path/k['checkpoint'];assert q.parent==path and q.resolve()==q and q.suffix=='.pt' and q.name.startswith('step-')
    r=read(q.with_suffix('.json'))
    assert q.stat().st_nlink==1 and q.stat().st_size==k['checkpoint_bytes']==r['bytes']
    assert q.name==r['checkpoint'] and r['program']==runner_fingerprint() and r['independent_cpu_read']
    assert r['arm']==arm and r['mode']=='formal' and r['step']==k['step'] and sha(q)==r['sha256']==k['checkpoint_sha256']
    return q,r

def formal_terminal(path,arm,ref,h):
    e=read(path/'export/export-complete.json')
    assert e['images']==600 and not e['labels_read'] and e['arm']==arm and e['checkpoint_sha256']==ref['sha256']
    assert sha(path/'export/export-complete.json')==h
    f=path/'gpu-terminal.json'; token=os.environ['MMD_QUEUE_RUN_TOKEN']
    r={'outcome':'COMPLETE','arm':arm,'updates':STEPS,'prior_updates':2100,'native_export_sha256':h,
       'checkpoint_sha256':ref['sha256'],'images':600,'peak_native_reserved':torch.cuda.max_memory_reserved(),
       'r5_run_token':token}
    if not f.exists():emit(f,r);return
    # The output may have been sealed just before a worker interruption. Re-read, not re-forward.
    prior=read(f)
    assert all(prior[k]==r[k] for k in ('outcome','arm','updates','native_export_sha256','checkpoint_sha256','images'))
    emit(path/'terminal-history'/(sha(f)+'.json'),prior)
    out=f.with_name(f.name+'.'+token+'.pending')
    with out.open('xb') as w:w.write(content(r));w.flush();os.fsync(w.fileno())
    os.replace(out,f);fsdir(path)
def newest(path):
 for f in sorted(path.glob('step-*.json'),reverse=True):
  d=read(f);p=path/d['checkpoint'];assert p.parent==path and p.suffix=='.pt'
  if p.exists() and sha(p)==d['sha256']:return p,d
 raise FileNotFoundError(str(path))
def restore(pp,param,ema,o,sch,arm,mode,base,parent_head,path,records):
 receipt=read(pp.with_suffix('.json'));pin(pp,receipt['sha256'])
 s=read_state(pp,arm,mode);j=s['step']
 assert base==s['model_before_train'] and parent_head==s['parent_head'] and set(s['raw'])==set(param)
 with torch.no_grad():
  for k,t in param.items():t.copy_(s['raw'][k]);ema[k].copy_(s['ema'][k])
 o.load_state_dict(s['optimizer']);sch.load_state_dict(s['scheduler'])
 random.setstate(s['rng']['python']);np.random.set_state(s['rng']['numpy']);torch.set_rng_state(s['rng']['torch'])
 if mode!='cpu':torch.cuda.set_rng_state_all(s['rng']['cuda'])
 assert s['next_images']==[records[i]['id'] for i in s['order'][2*j:2*j+2]]
 assert hstate((k,v) for k,v in param.items())==receipt['raw']
 assert receipt['next_flip']==s['next_flip'] and receipt['next_images']==s['next_images']
 append(path/'restore.jsonl',{'step':j,'pid':os.getpid(),'checkpoint':receipt['sha256'],'next_images':s['next_images'],'next_flip':s['next_flip'],'lr':sch.get_last_lr()})
 return j,receipt
def observer():
 m=pin(R/'runs/research/astra-r9-solov2-r50-native-mask-h600-20261221a/h600-images.tsv',IMAGE_MANIFEST)
 rows=[v.split('\t') for v in m.read_text().splitlines()]
 assert len(rows)==len({r[0] for r in rows})==600
 return rows
def native_one(n,r,native):
 stem,name,w,h,dig=r;w=int(w);h=int(h)
 p=pin(Path(name),dig)
 q=L.prepare([dict(id=-1,file_name=str(p),width=w,height=h)],{},None)
 with torch.no_grad():
  f,s=encode(n,q,'C'); h6=n.bbox_head
  assert native['nms_pre']==int(h6.test_cfg.nms_pre)
  z=L.native(h6,heads(h6),f,s)[0]
 assert len(z)<=300 and all(len(a)==6 and 0<=a[0]<12 and .001-1e-8<=a[1]<=1.0 and 0<=a[2]<a[4]<=w+1e-4 and 0<=a[3]<a[5]<=h+1e-4 and all(math.isfinite(k) for k in a) for a in z)
 assert all(a[1]>=b[1] for a,b in zip(z,z[1:]))
 return z,[w,h]
def generate(n,param,ema,path,arm,mode,j,ref,limit):
 ob=observer();native={'score_thr':.001,'nms_iou':.70,'max_per_img':300,'nms_pre':int(n.bbox_head.test_cfg.nms_pre)}
 assert native['nms_pre']>0
 with torch.no_grad():
  for k,t in param.items():t.copy_(ema[k])
 assert hstate((k,t) for k,t in param.items())==ref['ema']
 out=path/('export' if limit==600 else 'native');out.mkdir(exist_ok=True);hh={};total=0;nonempty=0
 for r in ob[:limit]:
  if pause():print('R5 pause; durable native shards preserved',flush=True); raise SystemExit(75)
  safety('cpu' if mode=='cpu' else 'cuda');stem=r[0];p=out/(stem+'.json.gz')
  if p.exists():
   z=json.loads(gzip.decompress(p.read_bytes()))
   assert z['stem']==stem and z['checkpoint_sha']==ref['sha256'] and z['input_sha']==r[4] and z['size']==[int(r[2]),int(r[3])] and z['arm']==arm
  else:
   zz,size=native_one(n,r,native);z={'stem':stem,'size':size,'checkpoint_sha':ref['sha256'],'input_sha':r[4],'arm':arm,'rows':zz}
   emit(p,gzip.compress(content(z),1,mtime=0),True)
  hh[stem]=sha(p);total+=len(z['rows']);nonempty+=bool(z['rows'])
  if len(hh)%100==0:print('NATIVE',arm,len(hh),flush=True)
 assert len(hh)==limit
 return emit(out/'export-complete.json',{'outcome':'COMPLETE','arm':arm,'mode':mode,'step':j,'images':limit,'checkpoint_sha256':ref['sha256'],'labels_read':False,'native':native,'rows':total,'nonempty_images':nonempty,'manifest_sha256':IMAGE_MANIFEST,'shard_sha256':hh})
def signal_pause(sig,frm):
 global stop_requested
 stop_requested=True
def pause():
 if stop_requested:return True
 pause=os.environ.get('MMD_PAUSE_FILE')
 return bool(pause and Path(pause).is_file())
def run():
 a=argparse.ArgumentParser();a.add_argument('phase',choices=('verify','pilot1','pilot2','fit','fit-resume','export','export-resume'));a.add_argument('--arm',choices=ARMS,required=True);a.add_argument('--mode',choices=('cpu','smoke','formal'),required=True);a.add_argument('--load',type=Path)
 args=a.parse_args();arm=args.arm;mode=args.mode;resume=args.phase.endswith('-resume');phase=args.phase.removesuffix('-resume')
 assert phase=='verify' or args.load is None
 assert Path(sys.executable)==PY and Path.cwd()==R
 if phase=='verify':
  assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
  import torch as th,numpy as n
  global torch,np
  torch=th;np=n;torch.set_num_threads(1)
  print(json.dumps(state_report(args.load,arm,mode)),flush=True);return
 dev='cpu' if mode=='cpu' else 'cuda';safety(dev,True)
 signal.signal(signal.SIGTERM,signal_pause);signal.signal(signal.SIGINT,signal_pause)
 if phase in ('fit','export'):assert mode=='formal'
 else:assert mode!='formal'
 path=D/mode/arm;path.mkdir(parents=True,exist_ok=True)
 load_lib();path_seed()
 if dev=='cuda':
  assert torch.cuda.is_available() and torch.cuda.device_count()==1
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  torch.backends.cudnn.benchmark=False
  torch.cuda.set_per_process_memory_fraction(min(1.0,CAP/torch.cuda.get_device_properties(0).total_memory),0)
 n,groups,param,ema,optim,sch,base,head=boot(arm,dev)
 order,flip,plan_hash=plan();start_wall=time.monotonic();rng=0
 start=0;checkpoint_path=None;prev=None
 if phase=='export':
  bound=broker_resume(path/'train')
  assert not bound or resume
  p,ref=bound or committed_fit(path/'train',arm);assert ref['step']==STEPS and read(path/'train-complete.json')['final_checkpoint']==ref['sha256']
  committed_R5(path/'train',p,ref,arm,'export')
  # Export may load a final full checkpoint, but it never opens training labels.
  z=read_state(p,arm,mode)
  assert z['model_before_train']==base and z['parent_head']==head and z['step']==STEPS
  for k,t in ema.items():t.copy_(z['ema'][k])
  h=generate(n,param,ema,path,arm,mode,STEPS,ref,600)
  formal_terminal(path,arm,ref,h)
  return
 full,ann=train_data();train=path/'train';train.mkdir(exist_ok=True)
 if phase=='fit':
  exact=broker_resume(train)
  if resume:
   pp,rr=exact or committed_fit(train,arm)
   start,prev=restore(pp,param,ema,optim,sch,arm,mode,base,head,path,full)
  else:
   assert not exact and not (train/'fit-rolling.json').exists() and not any(train.glob('step-*.json')), 'formal start cannot reuse an existing generation'
 elif phase=='pilot2':
  pp,rr=newest(train)
  start,prev=restore(pp,param,ema,optim,sch,arm,mode,base,head,path,full)
 elif any(train.glob('step-*.json')):
  pp,rr=newest(train);assert rr['step']>=1
  return
 end=STEPS if phase=='fit' else 1 if phase=='pilot1' else 2 if mode=='cpu' else 32
 assert (phase!='pilot2' or start==1 or start==end) and 0<=start<=end
 if phase=='fit' and (path/'train-complete.json').exists():
  assert start==STEPS and prev['sha256']==read(path/'train-complete.json')['final_checkpoint'];return
 if phase=='pilot2' and (path/'admission.json').exists():
  assert start==end and prev['sha256']==read(path/'admission.json')['checkpoint_sha256'];return
 samples=[]
 for j in range(start,end):
  if pause():print('R5 pause; last independently verified generation preserved',flush=True); raise SystemExit(75)
  safety(dev)
  sl=slice(2*j,2*j+2);row=[full[i] for i in order[sl]]
  diag=(j in (0,1,31) or (j+1)%700==0)
  met=update(n,param,ema,optim,sch,row,ann,flip[sl],arm,diag)
  met.update(step=j+1,images=[r['id'] for r in row],flips=flip[sl],attempt=os.getpid())
  if dev=='cuda':
   met['reserved']=torch.cuda.max_memory_reserved();met['allocated']=torch.cuda.max_memory_allocated();assert met['reserved']<=CAP
  append(path/'steps.jsonl',met);samples.append(met)
  if j==0 or (j+1==32 or (j+1)%700==0) and phase=='fit' or j+1==end:
   checkpoint_path,prev=checkpoint(train,arm,mode,j+1,param,groups,ema,optim,sch,base,head,order,flip,plan_hash,full)
   if mode=='formal':
    committed_R5(train,checkpoint_path,{'checkpoint':checkpoint_path.name,**prev},arm,'fit')
  if j+1==32 and phase=='fit':
   table=[x['seconds'] for x in samples if x['step']>5]
   emit(path/f'first32-{os.getpid()}.json',{'checkpoint_sha256':prev['sha256'],'successful_updates':32,'rate_warm_updates_seconds':table,'peak_reserved':met['reserved'],'assurance':'independent generation readback'})
  if diag or (j+1)%100==0:print(json.dumps({'arm':arm,**met}),flush=True)
 if phase=='pilot1':
  assert prev and prev['step']==1
  emit(path/'first.json',{'arm':arm,'mode':mode,'checkpoint_sha256':prev['sha256'],'first':samples[-1],'groups':{k:len(v) for k,v in groups.items()},'parameters':{k:sum(p.numel() for _,p in v) for k,v in groups.items()},'parent_head':head,'initial_model':base,'optimizer':'fresh AdamW','step':1})
  return
 if phase=='pilot2':
  assert prev['step']==end
  h=generate(n,param,ema,path,arm,mode,end,prev,1)
  hist=[json.loads(x) for x in (path/'steps.jsonl').read_text().splitlines()]
  rows={q['step']:q for q in hist};assert set(range(1,end+1))<=set(rows)
  base1=read(path/'first.json');assert base1['checkpoint_sha256']!=prev['sha256'] and base1['parent_head']==head
  assert rows[2]['images']==[full[i]['id'] for i in order[2:4]] and rows[2]['flips']==flip[2:4]
  stable=[r['seconds'] for i,r in sorted(rows.items()) if i>=min(6,end) and i<=end]
  aa=sorted(stable);p90=aa[min(len(aa)-1,int(len(aa)*.90))]
  emit(path/'admission.json',{'outcome':'COMPLETE','arm':arm,'mode':mode,'initial_model':base,'parent_head':head,'effective_updates':end,
    'first_checkpoint':base1['checkpoint_sha256'],'checkpoint_sha256':prev['sha256'],'native_export_sha256':h,'wall':time.monotonic()-start_wall,
    'next_batch':rows[2]['images'],'p90_steady_seconds':p90,'median_steady_seconds':aa[len(aa)//2],
    'peak_reserved':max((r.get('reserved',0) for r in rows.values()),default=0),'swapped_best_total':sum(r.get('swapped_best',0) for r in rows.values()),
    'gpu_did_not_reuse_cpu_weights':mode=='smoke'})
  return
 assert phase=='fit' and prev['step']==STEPS
 emit(path/'train-complete.json',{'outcome':'COMPLETE','arm':arm,'new_successes':STEPS,'historical_updates':2100,'total_updates':STEPS+2100,'final_checkpoint':prev['sha256'],'parent':PARENT})
if __name__=='__main__':run()
