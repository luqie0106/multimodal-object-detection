"""No detector/GT-driven inference: frozen oracle-free depth affinity functions plus an annotation-side audit."""
from pathlib import Path
import os,sys,json,math,time,collections
import cv2 as cv
import numpy as np
assert os.getenv('CUDA_VISIBLE_DEVICES')==''
cv.setNumThreads(1)
t=time.monotonic();root=Path.cwd();out=Path(__file__).resolve().parent
sys.path.insert(0,str((root/'runs/research/astra-r7-guided-c2-paired-20261220a/source').resolve()))
import census,train_ledger
S=128; coords=(np.arange(S*3)+.5)/(S*3);dataset=root/'datasets/Train2000'
def load_depth(path):
 d=cv.imread(str(path),-1)
 assert d is not None
 if not (d.dtype==np.uint16 and d.ndim==2):return None
 with path.open('rb') as f:
  if f.read(8)!=b'\x89PNG\r\n\x1a\n':return None
 h,w=d.shape;b=d[np.ix_((h*coords).astype(int),(w*coords).astype(int))]
 b=b.reshape(S,3,S,3).transpose(0,2,1,3).reshape(S,S,9)
 nonzero=(b!=0).sum(2);idx=(8-nonzero//2)[...,None];a=np.take_along_axis(np.sort(b,axis=2),idx,2)[...,0]
 return np.where(nonzero>=5,np.log(np.maximum(a,1)).astype(np.float32),np.nan)
def load_rgb(path):
 x=cv.imread(str(path),1);assert x is not None
 r=cv.resize(x,(S,S),interpolation=cv.INTER_AREA).astype(np.float32)/255
 return cv.cvtColor(r,cv.COLOR_BGR2LAB)
def inside(u,b):
 return np.all(u[None]>=b[:,:2],axis=1)&np.all(u[None]<b[:,2:],axis=1)
def tuples(gt):
 b=np.asarray([v['bbox'] for v in gt],dtype=np.float64).reshape(-1,4)
 if not len(b):return []
 b[:,2:]+=b[:,:2]
 rows=[]
 # Four sides x three equal transverse positions. Partner coordinates ±distance
 # about the same pixel-center anchor: spatial RoPE/Euclidean costs cannot separate.
 for j,r in enumerate(b):
  found=set()
  for dim in (0,1):
   tr=1-dim
   for pol in (1,-1):
    k=dim if pol>0 else dim+2;side=r[k]
    for phase in (.25,.5,.75):
     xy=np.empty(2,np.int64);xy[tr]=int(r[tr]+phase*(r[tr+2]-r[tr]))
     xy[dim]=int(side)+pol
     ca=xy+.5;own=inside(ca,b)
     if not own[j] or int(own.sum())!=1:continue
     for ds in (2,4):
      p=xy.copy();p[dim]+=pol*ds;n=xy.copy();n[dim]-=pol*ds
      if min(np.min(p),np.min(n),np.min(xy))<0 or max(np.max(p),np.max(n),np.max(xy))>=S:continue
      m=(xy[0]//(S//2))
      if p[0]//(S//2)!=m or n[0]//(S//2)!=m:continue
      if np.sum(inside(p+.5,b))!=1 or not inside(p+.5,b)[j]:continue
      on=inside(n+.5,b)
      if on[j] or on.sum()>1:continue
      a=tuple(int(v[1]*S+v[0]) for v in (xy,p,n));key=a+(j,)
      if key in found:continue
      found.add(key);rows.append((a,j,int(on.sum()),ds))
 return rows
A,B=(census.load(k) for k in 'AB')
G=census.load('S')['scene_groups'];le,_=train_ledger.ledger(census,json.loads((root/'runs/data/mmd-r11-coco/train.json').read_text()))
results={};ivs={}
for tag,x in [('A',A),('B',B)]:
 ann=collections.defaultdict(list)
 for v in x['annotations']:
  if not v['iscrowd']:ann[v['image_id']].append(v)
 data=[];all_gt=collections.Counter();valid_img=0
 for ii,im in enumerate(x['images']):
  st=Path(im['file_name']).stem;sc=str(G[st]);vv=ann[im['id']]
  hard=set()
  if tag=='B' and vv:
   v=le[st];hard={(v['annotations'][j]['category_id'],tuple(np.round(v['annotations'][j]['bbox'],4))) for j in v['hard_indices']}
  hardj=[(v['category_id'],tuple(np.round(v['bbox'],4))) in hard for v in vv]
  all_gt['all']+=len(vv);all_gt['hard']+=sum(hardj)
  d=load_depth(dataset/'depth'/im['file_name'])
  if d is None:continue
  valid_img+=1
  labs=[dict(v,bbox=np.asarray(v['bbox'])*np.array([S/im['width'],S/im['height']]*2)) for v in vv]
  q=tuples(labs)
  if not q:continue
  ix=np.asarray([v[0] for v in q]);ds=np.roll(d,S//2,axis=1).flatten()[ix];dn=d.flatten()[ix]
  ok=np.isfinite(ds).all(1)&np.isfinite(dn).all(1)
  if not ok.any():continue
  cc=load_rgb(dataset/'visible'/im['file_name']).reshape(-1,3)[ix[ok]]
  r=np.linalg.norm(cc[:,1:]-cc[:,:1],axis=2)
  u=np.abs(dn[ok,1:]-dn[ok,:1]);s=np.abs(ds[ok,1:]-ds[ok,:1])
  for i,k in enumerate(np.flatnonzero(ok)):
   _,j,adj,offset=q[k]
   data.append(dict(scene=sc,group=f'{st}:{j}',cat=int(vv[j]['category_id']),hard=hardj[j],adjacent=adj,offset=offset,
    rgbdiff=float(r[i,1]-r[i,0]),realdiff=float(u[i,1]-u[i,0]),shiftdiff=float(s[i,1]-s[i,0])))
 results[tag]=dict(data=data,valid_images=valid_img,denominators=all_gt)
 print('EVIDENCE',tag,valid_img,len(data),len({k['group'] for k in data}),'seconds',round(time.monotonic()-t,1),flush=True)
def summary(data):
 if not data:return {}
 z=np.array([[x['rgbdiff'],x['realdiff'],x['shiftdiff']] for x in data]);a=z[:,0]/24.;rt=z[:,1]/.12;st=z[:,2]/.12
 pred=np.array([a,rt,st,a+rt,a+st]);wins=np.where(pred>0,1.,np.where(pred<0,0.,.5)).T
 grouped=collections.defaultdict(list)
 for i,row in enumerate(data):grouped[row['scene']].append(i)
 v=np.asarray([wins[idx].mean(0) for idx in grouped.values()])
 dg=v[:,3]-v[:,4]; rg=np.random.default_rng(4620);dist=dg[rg.integers(len(dg),size=(1800,len(dg)))].mean(1)
 return dict(triples=len(data),gt=len({k['group'] for k in data}),scenes=len(v),
     ordering=dict(zip(['RGB','real','shift','RGB+real','RGB+shift'],wins.mean(0).tolist())),
     scene_equal=dict(zip(['RGB','real','shift','RGB+real','RGB+shift'],v.mean(0).tolist())),
     scenes_real_beats_roll=int((dg>0).sum()),scenes_real_loses_roll=int((dg<0).sum()),
     scene_mean_paired_ci95=np.quantile(dist,(.025,.975)).tolist())
doc={}
for tag,kv in results.items():
 d=kv['data'];qq={k:v for k,v in kv.items() if k!='data'}
 for k,fn in [('all',lambda x:True),('rgb_ambiguous',lambda x:abs(x['rgbdiff'])<=5),('different_instance',lambda x:x['adjacent']),('old_no_geometry',lambda x:x['hard']),('old_no_geometry_rgb_ambiguous',lambda x:x['hard'] and abs(x['rgbdiff'])<=5)]:
  qq[k]=summary([v for v in d if fn(v)])
 qq['by_class']={c:summary([v for v in d if v['cat']==c]) for c in range(12)}
 doc[tag]=qq
doc['measured_wall_s']=time.monotonic()-t
(out/'affinity-aggregate.json').write_text(json.dumps(doc,indent=1)); print('DONE',doc['measured_wall_s'],flush=True)
