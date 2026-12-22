"""Fixed Train1400 B700 A-fit candidate-pair diagnostic; no H600/Test, inference, trainer or fusion."""
import sys,os,time,json,hashlib,resource
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import cv2 as cv
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
ROOT=Path.home()/'projects/mmd'
DISK=Path.home()/'.local/share/mmd-q-ssd-20261221'
OUT=DISK/'depth-pair-identity-1222'
ROSTER=DISK/'dot-motion-private-1222/input-image-list.json'
RS='c6011809fc1a1b76b21efd8a390a5057ecbd0c8ee844ff74789b81e106bac5b0'
CFILE=ROOT/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source/census.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sh(s):return hashlib.sha256(s.encode()).hexdigest()
def dump(p,v):
 q=p.with_suffix('.pending')
 with q.open('x') as f:
  json.dump(v,f,allow_nan=False,separators=(',',':'),sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
 os.link(q,p);q.unlink()
def read(p):return json.loads(p.read_bytes())
def sample(box,other):
 g=(np.arange(11)+.5)/11
 g=.1+.8*g
 z=np.stack(np.meshgrid(g,g),-1).reshape(-1,2)*(box[2:]-box[:2])+box[:2]
 return z[(~((z>=other[:2])&(z<=other[2:])).all(1))&(z>=0).all(1)&(z<1).all(1)]
def at(x,z):
 idx=np.floor(z*np.array(x.shape[:2][::-1])).astype(int)
 return x[idx[:,1],idx[:,0]]
def measure(x,y,rgb,dep,sign):
 vals=[]
 for z in (sample(x,y),sample(y,x)):
  if len(z)<8:return None
  h=z.copy();h[:,0]=(h[:,0]+sign*.371)%1.
  m=at(dep,z);n=at(dep,h);keep=(m>0)&(n>0)
  if keep.sum()<8:return None
  col=at(rgb,z[keep]).astype(float);md=np.log(m[keep]);nd=np.log(n[keep])
  stats=lambda d:(float(np.median(d)),float(np.percentile(d,75)-np.percentile(d,25)))
  vals.append((col.mean(0),stats(md),stats(nd),float(keep.mean())))
 a,b=vals
 rg=float(np.linalg.norm(a[0]-b[0])/255.)
 def f(k):
  u,v=a[k],b[k];d=abs(u[0]-v[0]);dis=(u[1]+v[1])/2.
  return [d,dis,d/(.02+dis)]
 return [rg,min(a[3],b[3]),max(a[3],b[3])],f(1),f(2)
def blind(C):
 assert sha(ROSTER)==RS
 roster=read(ROSTER);A=roster['A'];B=roster['B']
 assert len(A)==len(B)==700 and not (set(A)&set(B) or set(A.values())&set(B.values()))
 scenes=sorted(set(B.values()),key=lambda s:sh('46:scene:'+s))[:96]
 banks={k:C.load(k) for k in 'FRD'};banks['F']=banks['F']['rows']
 assert all(set(z)=={Path(n).stem for n in B} for z in banks.values())
 rows={};den=Counter()
 for name,scene in sorted(B.items()):
  if scene not in scenes:continue
  den['roster_images']+=1
  # Exact filename pairing, original native samples, raw uint16/equal 2D raster, not CSV/JPEG as depth.
  assert Path(name).name==name
  vis=ROOT/'datasets/Train2000/visible'/name; d=ROOT/'datasets/Train2000/depth'/name
  if not d.is_file():den['missing_depth']+=1;continue
  with d.open('rb') as f:sig=f.read(8)
  if sig!=b'\x89PNG\r\n\x1a\n':den['non_png_depth']+=1;continue
  depth=cv.imread(str(d),cv.IMREAD_UNCHANGED);rgb=cv.imread(str(vis),cv.IMREAD_COLOR)
  if depth is None or rgb is None or depth.ndim!=2 or depth.dtype!=np.uint16 or depth.shape!=rgb.shape[:2]:
   den['decode_type_or_raster_mismatch']+=1;continue
  den['eligible_depth_raster_images']+=1
  stem=Path(name).stem; p=[];fams=[]
  for i,k in enumerate('FRD'):
   q=np.asarray(banks[k][stem],float).reshape(-1,6)
   assert np.isfinite(q).all()
   ids=np.flatnonzero((q[:,5]>=.10)&(q[:,3:5]>0).all(1))
   ids=sorted(ids,key=lambda j:(-q[j,5],j))[:30]
   p.extend(q[ids]);fams.extend((i,int(j)) for j in ids)
  if not p:continue
  p=np.asarray(p);box=C.xy(p[:,1:5]);I=C.iou(box,box)
  pairs=[(i,j) for i,j in zip(*np.triu_indices(len(box),1))
         if p[i,0]==p[j,0] and fams[i][0]!=fams[j][0] and .35<=I[i,j]<=.85]
  den['eligible_pairs_before_cap']+=len(pairs)
  pairs=sorted(pairs,key=lambda v:(-min(p[v[0],5],p[v[1],5]),v))[:96];den['capped_pairs']+=len(pairs)
  sgn=-1 if int(sh('46:pair-placebo:'+name),16)%2 else 1
  ans=[]
  for i,j in pairs:
   ans0=measure(box[i],box[j],rgb,depth,sgn)
   if ans0 is None:den['unsupported_common_depth_pairs']+=1;continue
   u,v=p[i],p[j];rgb0,t,s=ans0
   feat=[float(I[i,j]),float(min(u[5],v[5])),float(max(u[5],v[5])),
       *np.abs(np.log(u[3:5]/v[3:5])).tolist(),float(np.log(np.sqrt(np.prod(u[3:5])*np.prod(v[3:5])))),*rgb0]
   ans.append([int(u[0]),fams[i],fams[j],box[i].tolist(),box[j].tolist(),feat,t,s])
  if ans:rows[name]=[scenes.index(scene),ans];den['pair_depth_images']+=1
 dump(OUT/'blind.json',dict(code=sha(Path(__file__)),roster=RS,scene_hashes=[sh(x) for x in scenes],
      candidate_pins={k:C.P[k][1] for k in 'FRD'},support=dict(den),images=rows,labels_opened=False))
 dump(OUT/'before-labels.json',dict(blind_sha256=sha(OUT/'blind.json'),contract_sha256=sha(OUT/'CONTRACT.md'),labels_opened=False))
def score(C):
 assert sha(OUT/'blind.json')==read(OUT/'before-labels.json')['blind_sha256']
 x=read(OUT/'blind.json'); b=C.load('B');gt=defaultdict(list)
 im={i['file_name']:i for i in b['images']}
 for u in b['annotations']:
  if not u['iscrowd']:gt[u['image_id']].append(u)
 vals=[];Ct=Counter()
 for name,(sc,rows) in x['images'].items():
  image=im[name]; g=gt[image['id']]
  if not g:continue
  bb=np.asarray([z['bbox'] for z in g],float);bb[:,2:]+=bb[:,:2];bb/=np.array([image['width'],image['height']]*2)
  cl=np.asarray([z['category_id'] for z in g])
  for cls,r0,r1,u,v,F,T,S in rows:
   arr=C.iou(np.array([u,v]),bb)*(cl[None]==cls)
   best=np.sort(arr,axis=1);match=arr.argmax(1);best1=best[:,-1]
   if np.any(best1<.5) or (len(g)>1 and np.any(best1-best[:,-2]<.05)):
    Ct['unmatched_or_ambiguous']+=1;continue
   vals.append([sc,name,cls,int(match[0]!=match[1]),F,T,S])
 assert vals
 sc=np.array([a[0] for a in vals]);y=np.array([a[3] for a in vals]);features=[np.array([a[j] for a in vals]) for j in (4,5,6)]
 counts=Counter(a[1] for a in vals);weights=np.array([1./counts[o[1]] for o in vals])
 pred={};coef={}
 for k,X in zip(('G','T','P'),(features[0],np.c_[features[0],features[1]],np.c_[features[0],features[2]])):
  z=np.zeros(len(y))
  for f in range(5):
   tr=sc%5!=f;te=~tr;assert len(set(y[tr]))==2 and not set(sc[tr])&set(sc[te])
   ma=X[tr].mean(0);sd=np.maximum(X[tr].std(0),1e-8);a=np.c_[np.ones(len(y)),(X-ma)/sd]
   w=weights[tr];at=a[tr]
   def loss(v):
    q=at@v;vv=np.r_[0,v[1:]]
    return np.sum(w*(np.logaddexp(0,q)-y[tr]*q))+2*(vv@vv),at.T@(w*(expit(q)-y[tr]))+4*vv
   r=minimize(loss,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True);assert r.success,r.message
   z[te]=a[te]@r.x;coef[k+str(f)]=[ma.tolist(),sd.tolist(),r.x.tolist()]
  pred[k]=z
 def metric(m):
  Y=y[m];n=len(Y);A={}
  for k,z in pred.items():
   q=z[m];l=np.logaddexp(0,q)-Y*q
   auc=(rankdata(q)[Y==1].sum()-Y.sum()*(Y.sum()+1)/2)/(Y.sum()*(n-Y.sum())) if 0<Y.sum()<n else None
   A[k]=dict(nll=float(l.mean()),scene_macro_nll=float(np.mean([l[sc[m]==s].mean() for s in set(sc[m])])),auc=float(auc) if auc is not None else None)
  return dict(n=n,different=int(Y.sum()),scenes=len(set(sc[m])),metrics=A)
 for v,z in zip(vals,zip(*(pred[k] for k in 'GTP'))): v.extend(map(float,z))
 dump(OUT/'pair-readout-private.json',dict(rows=vals,coefficients=coef))
 Ct['matched']=len(vals)
 res=dict(aggregate=metric(np.ones(len(vals),bool)),by_class={str(k):metric(np.array([a[2]==k for a in vals])) for k in sorted({a[2] for a in vals})},
    by_common_support={k:metric(m) for k,m in [('lower',features[0][:,-2]<.8),('higher',features[0][:,-2]>=.8)] if m.any()},
    by_proposal_iou={k:metric(m) for k,m in [('lower',features[0][:,0]<.6),('higher',features[0][:,0]>=.6)] if m.any()},
    exclusions=dict(Ct),support=x['support'],seal_sha256=sha(OUT/'before-labels.json'),
    coefficient_and_readout_sha256=sha(OUT/'pair-readout-private.json'))
 return res
if __name__=='__main__':
 assert Path.cwd()==ROOT and os.getenv('CUDA_VISIBLE_DEVICES')==''
 cv.setNumThreads(1);sys.path.insert(0,str(CFILE.parent))
 import census as C
 start=time.monotonic();clock=time.process_time()
 if sys.argv[1]=='blind':blind(C)
 else:
  v=score(C);v.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-clock,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  dump(OUT/'aggregate.json',v);print(json.dumps(v))
