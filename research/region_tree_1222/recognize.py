"""Can independent geometry survive a fixed real MMD class readout? No GT/old detector input."""
from probe import *
import torch
import torch.nn.functional as NF
M=ROOT/'runs/research/astra-mask-vanilla-extend-prep-20261221a';sys.path.insert(0,str(M))
import resume
from detector import native
import e05_competition_eval as E
HEAD='5dbd68eec9dd39a4bf3ec5100545016cac3cf46dda3ab31eb1fef800d915a9d1'
@torch.inference_mode()
def detect():
 start=time.monotonic(); torch.set_num_threads(1);model=resume.model('cpu').eval();n=model.base;roi=n.roi_heads
 head=M/'formal/E5-vanilla.pth';source=M/'formal/E5.pt'
 assert sh(source)==HEAD
 d=torch.load(head,weights_only=True,map_location='cpu');assert d['n']==3500 and d['checkpoint']==HEAD and d['donor']==resume.d.DONOR and d['geometry']=='unchanged_donor'
 model.head.cls.load_state_dict(d['classifier'],strict=True)
 r=P/'candidates.private.json.gz';assert sh(r)==json.loads((P/'blind.json').read_bytes())['sha']
 regs=json.loads(gzip.decompress(r.read_bytes()));names,_=st(192);out={};times=[];sdir=P/'classified';sdir.mkdir(exist_ok=True)
 for i,s in enumerate(names):
  f=sdir/(hashlib.sha256(s.encode()).hexdigest()+'.json.gz')
  if not f.exists():
   rr=list((ROOT/'datasets/Train2000/visible').glob(s+'.*'));assert len(rr)==1
   bgr=cv2.imread(str(rr[0]));img=torch.from_numpy(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).permute(2,0,1).float().div_(255.)
   batch,_=n.transform([img],None);feat=n.backbone(batch.tensors);sizes=batch.image_sizes;h,w=sizes[0]
   orig,_=n.rpn(batch,feat); arms={'E5':orig[0]};arms.update({a:torch.tensor(b,dtype=torch.float32)[:,:4]*torch.tensor([w,h,w,h]) for a,b in regs[s].items()})
   # Each comparison uses same postprocessing, same NMS/threshold and same frozen head.
   # RPN reference gets original E5 box regressor. Component arms retain exact component coordinates.
   bank={}
   for a,p in arms.items():
    if not len(p):bank[a]=[];continue
    ff=torch.cat([roi.box_head(z) for z in roi.box_roi_pool(feat,[p],sizes).split(64)])
    cs=model.head.cls(NF.layer_norm(ff,(1024,)))
    if a=='E5':
     ss,ds=roi.box_predictor(ff);weights=ss.index_select(1,model.ids).softmax(-1)
     reg=(weights[...,None]*ds.reshape(-1,91,4).index_select(1,model.ids)).sum(1)
    else:reg=cs.new_zeros(len(p),4)
    b,score,lab=roi.postprocess_detections(cs,reg.repeat(1,13),[p],sizes)
    arow=n.transform.postprocess([dict(boxes=b[0],scores=score[0],labels=lab[0])],sizes,[img.shape[-2:]])[0]
    bank[a]=native(arow,img.shape[-2:])
   pub(f,gzip.compress(json.dumps(bank,separators=(',',':')).encode(),mtime=0))
  out[s]=sh(f)
  if (i+1)%32==0:print('native published',i+1,int(time.monotonic()-start),flush=True)
 pub(P/'classified-seal.json',json.dumps(dict(shards=out,all_four_arms=True,gt_read=False,geometry_source=sh(r),class_head=sh(head),unmodified_E5=HEAD,wall=time.monotonic()-start,cpu_s=time.process_time(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)).encode())
def ev():
 sdir=P/'classified'; seals=json.loads((P/'classified-seal.json').read_bytes()); names,sc=st(192)
 assert set(seals['shards'])==set(names)
 B=getdb(load('B')); old=(load('F')['rows'],load('R'),load('D'));gs={};ps=defaultdict(dict);table=Counter();classes=defaultdict(Counter);scn=defaultdict(set)
 for s in names:
  src=sdir/(hashlib.sha256(s.encode()).hexdigest()+'.json.gz');assert sh(src)==seals['shards'][s]
  dets=json.loads(gzip.decompress(src.read_bytes())); z=B[s];gtxy=xy(z[:,1:]);cat=z[:,0].astype(int);gs[s]=[E.Box(int(a[0]),tuple(a[1:])) for a in z]
  oo=np.concatenate([np.asarray(x[s]) for x in old]);oldgeom=iou(gtxy,xy(oo[:,1:5])).max(1)
  for a,bb in dets.items():ps[a][s]=[E.Box(int(k[0]),tuple(k[1:5]),float(k[5])) for k in bb]
  mm={}
  for a,bank in dets.items():
   b=np.asarray(bank[:100]).reshape(-1,6);q=iou(gtxy,xy(b[:,1:5]));ok=cat[:,None]==b[:,0][None,:];mm[a]=(q*ok).max(1) if len(b) else np.zeros(len(z))
  for v in [.5,.75,.85,.9,.95]:
   for group,mask in [('all',np.ones(len(z),bool)),('strict_old_no50',oldgeom<.5),('strict_old_below_current',oldgeom<v),('strict_3streams_sameE5_wrong', (oldgeom<v)&(mm['E5']<v))]:
    for a,vals in mm.items():
     k=f'{group}/{v}/{a}'; good=mask&(vals>=v);table[k]+=int(good.sum()); classes[k].update(cat[good].astype(str));scn[k].update([str(sc[s])] if good.any() else [])
 scores={a:E.score_competition(gs,x) for a,x in ps.items()}
 pub(P/'recognition.json',json.dumps(dict(B192_not_H600=True,train_images_seen_by_frozen_E5=True,score=scores,correct_class_coverage=dict(table),classes={k:dict(v) for k,v in classes.items()},scenes={k:len(v) for k,v in scn.items()},code=sh(Path(__file__)),native_receipt=sh(P/'classified-seal.json'),official_scorer=sh(Path(E.__file__))),indent=2).encode())
if __name__=='__main__':{'detect':detect,'score':ev}[sys.argv[1]]()
