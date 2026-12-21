import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import collections,gzip,hashlib,json,math,resource,sys,time,functools,itertools
from pathlib import Path
import cv2,numpy as np
cv2.setNumThreads(1)
L=Path(__file__).resolve().parent
ROOT=Path.cwd(); SRC=ROOT/'runs/research/dot62-blank-search-20261221'
sys.path.insert(0,str(SRC))
from census import load,xy,iou
from relation import getdb
SD=ROOT/'runs/research/dot62-sensor-fst-20261221a'
B_IDS=ROOT/'runs/research/c3r-20261214a/B.txt'
B_SHA='c3db56cf1475eebc3890e989c66e6aecd8bbe5a4c73a74edb5eca79a60e7253c'
CUT=(.5,.75,.85,.9,.95)
PASSES=[(0,0,32,18,4),(0,0,20,12,3),(12,0,32,12,3),(0,6,20,18,3),(12,6,32,18,3)]
ARMS=('T','S','C')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def publish(p,raw):
 t=p.with_name('.'+p.name+'.pending')
 with t.open('xb') as f:f.write(raw);f.flush()
 os.link(t,p);t.unlink()
def semantic_cut(im):
 x=np.asarray(im,dtype=np.float32);g=np.reshape(x,(-1,x.shape[-1]));g=g-g.mean(0)
 g/=np.maximum(1e-8,np.linalg.norm(g,axis=1,keepdims=True))
 return g@g.T
try:
 from scipy.linalg import eigh as p_eigh
except ImportError:
 p_eigh=None
def eigen(a):
 if p_eigh is not None:return p_eigh(a,subset_by_index=(1,1),driver='evr',check_finite=False)[1][:,0]
 return np.linalg.eigh(a)[1][:,1]
def candidates(im,bounds):
 x1,y1,x2,y2,K=bounds;z=im[y1:y2,x1:x2];h,w=z.shape[:2]
 aff=semantic_cut(z);ok=np.ones(h*w,bool)
 out=[]
 for j in range(K):
  ix=np.flatnonzero(ok)
  if len(ix)<12:break
  sim=aff[np.ix_(ix,ix)]
  k=float(np.quantile(sim[np.triu_indices(len(ix),k=1)],.8))
  G=np.where(sim>=k,1.,.0001).astype('float64')
  np.fill_diagonal(G,0.)
  deg=G.sum(0);d=1/np.sqrt(np.maximum(deg,1e-15))
  v=eigen(np.eye(len(d))-(d*G)*d[:,None])*d
  vv=v-v.mean()
  seed=max(range(len(ix)),key=lambda q:(abs(vv[q]),-q))
  pred=vv>=0 if vv[seed]>=0 else vv<0
  corner={0,w-1,(h-1)*w,h*w-1}
  if sum(int(i) in corner for i in ix[pred])>=2:
   pred=~pred
  if not pred.any() or pred.all():break
  mask=np.zeros(h*w,np.uint8);mask[ix[pred]]=1
  _,lab,st,cents=cv2.connectedComponentsWithStats(mask.reshape(h,w),connectivity=4)
  mask_lab=lab.ravel()
  seeds=[int(i) for i in np.argsort(-np.abs(vv),kind='stable') if pred[i] and mask_lab[ix[i]]>0]
  if not seeds:break
  take=0
  for i in seeds:
   at=int(mask_lab[ix[i]])
   if st[at,cv2.CC_STAT_AREA]>=2:
    take=at;break
  if not take:
   ok[ix[pred]]=False
   continue
  idx=mask_lab[ix]==take
  ok[ix[idx]]=False
  xx,yy,ww,hh,a=map(int,st[take])
  if a>=.80*h*w:continue
  rows=G[idx,:];conn=float(rows[:,~idx].sum());vol=float(rows.sum());rest=float(G.sum()-vol)
  score=1.-conn/max(min(vol,rest),1e-8)
  out.append([(x1+xx)/32,(y1+yy)/18,(x1+xx+ww)/32,(y1+yy+hh)/18,score,a])
 return out
def picked(stem,T,C=None):
 arms={k:[] for k in ARMS}
 key=int.from_bytes(hashlib.sha256(('visibility_mask_cut_seed46|'+stem).encode()).digest()[:8],'big')
 for i,b in enumerate(PASSES):
  x1,y1,x2,y2,K=b
  arms['T']+=candidates(T,b)
  S=T.copy();v=T[y1:y2,x1:x2]
  sgn1=1 if (key>>i)&1 else -1;sgn2=1 if (key>>(8+i))&1 else -1
  S[y1:y2,x1:x2]=np.roll(v,(sgn1*max(1,(y2-y1)//3),sgn2*max(1,(x2-x1)//3)),axis=(0,1))
  arms['S']+=candidates(S,b)
  arms['C']+=candidates(C,b)
 for a,b in arms.items():
  ordered=sorted(b,key=lambda r:-r[4]);keep=[]
  for r in ordered:
   if keep and np.max(iou(np.asarray([r[:4]]),np.asarray(keep)[:,:4]))>.8:continue
   keep.append(r)
  arms[a]=keep
 n=min(12,*(len(x) for x in arms.values()))
 return {k:ar[:n] for k,ar in arms.items()},dict((a,len(x)) for a,x in arms.items())
def inputs(stem):
 v=list((ROOT/'datasets/Train2000/visible').glob(stem+'.*'));assert len(v)==1
 rgb=cv2.imread(str(v[0]),cv2.IMREAD_COLOR);assert rgb is not None and rgb.shape[0]*16==rgb.shape[1]*9
 z=cv2.resize(rgb,(448,252),interpolation=cv2.INTER_AREA).astype('float32')/255
 lab=cv2.cvtColor(z,cv2.COLOR_BGR2LAB)
 # Width-height and color ranges normalized before image-token appearance statistics.
 lab*=np.array([.01,1/128,1/128],np.float32)
 blocks=lab.reshape(18,14,32,14,3).transpose(0,2,1,3,4).astype('float32')
 g=np.hypot(cv2.Sobel(lab[:,:,0],cv2.CV_32F,1,0),cv2.Sobel(lab[:,:,0],cv2.CV_32F,0,1))
 g=g.reshape(18,14,32,14).transpose(0,2,1,3)
 x=np.concatenate([blocks.mean((2,3)),blocks.std((2,3)),g.mean((2,3))[:,:,None]],axis=-1)
 x=(x-x.mean((0,1),keepdims=True))/np.maximum(x.std((0,1),keepdims=True),.01)
 return x
def select():
 sc=load('S')['scene_groups'];assert sha(B_IDS)==B_SHA
 b=B_IDS.read_text().splitlines();assert len(b)==len(set(b))==700
 by=collections.defaultdict(list)
 for x in b:by[str(sc[x])].append(x)
 def key(x):return hashlib.sha256(('tokencut46|'+x).encode()).digest()
 stems=[min(by[g],key=key) for g in sorted(by,key=key)[:192]]
 assert len(stems)==len(set(stems))==192
 return stems,sc
def blind():
 start=time.monotonic();names,_=select();need=set(names)
 train=[Path(s.strip().replace('\\','/')).stem for s in (ROOT/'.e02-split/multimodal_train_70.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
 assert len(train)==len(set(train))==1400 and need<=set(train)
 hs=SD/'source-seal.json'; seal=json.loads(hs.read_bytes());call=[];rows={}; used={}
 ts=collections.Counter()
 for o in range(0,1400,20):
  check=need&set(train[o:o+20])
  if not check:continue
  p=SD/'cache'/f'patch-{o}.npz'
  h=sha(p);assert h==seal['cache_files'][p.name];used[p.name]=h
  with np.load(p,allow_pickle=False) as z:
   ids=z['stems'].tolist();f=z['x'];assert ids==train[o:o+20] and f.shape==(20,18,32,384) and f.dtype==np.float16
   for j,s in enumerate(ids):
    if s not in check:continue
    c=inputs(s);x=f[j];assert np.isfinite(x).all()
    b,tot=picked(s,x,c)
    rows[s]=b
    for name in ARMS:ts['geometric_available_'+name]+=tot[name]
    ts['matched_capacity']+=len(b['T'])
    if len(rows)%16==0:print('blind',len(rows),round(time.monotonic()-start,1),flush=True)
 assert set(rows)==need
 pack=gzip.compress(json.dumps(rows,sort_keys=True,separators=(',',':')).encode(),mtime=0)
 p=L/'candidates.private.json.gz';publish(p,pack)
 receipt=dict(images=len(rows),only_Train1400_ids=True,anchors_from_cached_DINO_not_detector=True,labels_read=False,B_old_predictions_read=False,
   model_source_manifest_sha=sha(hs),cache_shards=len(used),cache_checks_sha=hashlib.sha256(json.dumps(used,sort_keys=True).encode()).hexdigest(),
   candidate_sha=sha(p),numerics='scipy subset' if p_eigh else 'numpy eigh',counts=dict(ts),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 publish(L/'blind-seal.json',json.dumps(receipt,sort_keys=True,indent=2).encode())
 print('blind sealed',receipt,flush=True)
def oracle(zz):
 scaled=zz*np.array([32,18,32,18],float)
 ed=[]
 for x in scaled:ed.append(sorted(set([math.floor(x),math.ceil(x)])))
 v=np.asarray([[x/32,y/18,b/32,t/18] for x,y,b,t in itertools.product(*ed) if 0<=x<b<=32 and 0<=y<t<=18],float).reshape(-1,4)
 return float(iou(zz[None],v).max()) if len(v) else 0.0
def score():
 start=time.monotonic();p=L/'blind-seal.json';assert p.is_file()
 r=json.loads(p.read_bytes());q=L/'candidates.private.json.gz';assert sha(q)==r['candidate_sha'] and not r['labels_read'] and not r['B_old_predictions_read']
 bank=json.loads(gzip.decompress(q.read_bytes()));names,sc=select();assert set(bank)==set(names)
 B=load('B');gt=getdb(B);classes={x['id']:x['name'] for x in B['categories']}
 f=load('F')['rows'];rr=load('R');d=load('D')
 out=collections.Counter();ss=collections.defaultdict(set);cs=collections.defaultdict(collections.Counter);ds=collections.defaultdict(collections.Counter)
 def count(k,arr,cats,scene):
  n=int(arr.sum());out[k]+=n
  if n:ss[k].add(scene)
  for i in np.flatnonzero(arr):cs[k][classes[int(cats[i])]]+=1
 for name in names:
  z=gt[name];scene=sc[name];cats=z[:,0].astype(int);y=xy(z[:,1:])
  original=np.concatenate([np.asarray(arm[name],float) for arm in (f,rr,d)])
  original=original[(original[:,3]>0)&(original[:,4]>0)]
  b=iou(y,xy(original[:,1:5])).max(1) if len(original) else np.zeros(len(y))
  native={}; yprior=np.array([oracle(zz) for zz in y]);small=1024*576*z[:,3]*z[:,4]<32**2
  count('all_GT',np.ones(len(y),bool),cats,scene);count('old_missing_.50',b<.5,cats,scene)
  count('old_missing_small_.50',(b<.5)&small,cats,scene)
  for k,bk in bank[name].items():
   a=np.asarray(bk,float).reshape(-1,6)
   native[k]=iou(y,a[:,:4]).max(1) if len(a) else np.zeros(len(y))
  for t in CUT:
   ts=str(t);g0=b<t
   groups={'all':np.ones(len(y),bool),'old_missing_50':b<.50,'old_below_current':g0,'old_missing_50_small':(b<.50)&small}
   for h,gg in groups.items():
    count(ts+':'+h+':denominator',gg,cats,scene)
    count(ts+':'+h+':lattice_oracle',gg&(yprior>=t),cats,scene)
    for k,v in native.items():count(ts+':'+h+':'+k,gg&(v>=t),cats,scene)
    for k in ('S','C'):
     kk=ts+':'+h+':T-'+k
     gain=gg&(native['T']>=t)&(native[k]<t);loss=gg&(native['T']<t)&(native[k]>=t)
     count(kk+':gain',gain,cats,scene);count(kk+':loss',loss,cats,scene);ds[kk][scene]+=int(gain.sum()-loss.sum())
 for k in ARMS:out['count:'+k]=sum(len(x[k]) for x in bank.values())
 ret=dict(blind_seal_sha=sha(p),receipt=r,counters=dict(out),scenes={k:len(v) for k,v in ss.items()},
  by_class={k:dict(v) for k,v in cs.items()},scene_net_sign={k:{'gain':sum(x>0 for x in v.values()),'loss':sum(x<0 for x in v.values())} for k,v in ds.items()},
  score_wall_sec=time.monotonic()-start,score_cpu_sec=time.process_time(),score_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  mAP_or_TP=False)
 publish(L/'aggregate.json',json.dumps(ret,sort_keys=True,indent=2).encode())
 print('aggregate',sha(L/'aggregate.json'),flush=True)
if __name__=='__main__':
 {'blind':blind,'score':score}[sys.argv[1]]()
