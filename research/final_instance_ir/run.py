"""Training-only same-scene thermal matching. Never traverses other dataset partitions."""
import json, hashlib, sys, os,time,resource,math
from pathlib import Path
from collections import Counter
import cv2, numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
cv2.setNumThreads(1)
R=Path.home()/'projects/mmd'; D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-instance-ir-final-1222'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def h(*a):return hashlib.sha256('|'.join(map(str,(46,*a))).encode()).hexdigest()
def dump(f,data):
 b=json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False).encode()
 if f.exists():assert f.read_bytes()==b;return
 p=f.with_suffix('.partial');p.write_bytes(b);assert p.read_bytes()==b;p.replace(f)
def window(b):
 x,y,X,Y=b;w=X-x;hg=Y-y;return x-round(w*.25),y-round(hg*.25),X+round(w*.25),Y+round(hg*.25)
def bounded(b,w,hg):return b[0]>=0 and b[1]>=0 and b[2]<=w and b[3]<=hg
def sm(ii,b):x,y,X,Y=b;return ii[Y,X]-ii[y,X]-ii[Y,x]+ii[y,x]
def area(b):return (b[2]-b[0])*(b[3]-b[1])
def desc(im,b):
 e=window(b);x,y,X,Y=e
 a=cv2.resize(im[y:Y,x:X],(24,24),interpolation=cv2.INTER_AREA).astype(np.float32)/255
 if a.ndim==2:a=a[:,:,None]
 # center 16x16/24: exact for knots divisible by four, rounding small boxes documented.
 cen=a[4:20,4:20]; ring=np.concatenate([a[:4].reshape(-1,a.shape[2]),a[-4:].reshape(-1,a.shape[2]),a[4:20,:4].reshape(-1,a.shape[2]),a[4:20,-4:].reshape(-1,a.shape[2])])
 dif=cen.mean((0,1))-ring.mean(0);out=[dif,np.abs(dif),cen.std((0,1)),ring.std(0),cen.mean((0,1))]
 for ax in (0,1):out.append(np.abs(np.diff(cen,axis=ax)).mean((0,1)))
 tile=cen.reshape(4,4,4,4,-1).mean((1,3));out.extend([t-ring.mean(0) for t in tile.reshape(16,-1)])
 return np.concatenate(out),np.mean(np.abs(dif))
def ex():
 ann=R/'runs/data/mmd-r11-coco/train.json';sc=R/'runs/val/mmd-r4a-scene-reviewed.json'
 assert digest(ann)=='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
 assert digest(sc)=='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
 a=json.loads(ann.read_text());m=json.loads(sc.read_text())['scene_groups']; groups={}; by={}
 for im in a['images']:groups.setdefault(str(m[Path(im['file_name']).stem]),[]).append(im)
 for v in a['annotations']:
  if not v.get('iscrowd'):by.setdefault(v['image_id'],[]).append(v)
 plan=[(s,min(groups[s],key=lambda i:h('frame',i['file_name']))) for s in sorted(groups,key=lambda s:h('scene',s))[:96]]
 dump(D/'plan.json',dict(images=plan,sha_ann=digest(ann),sha_scene=digest(sc)));tic=time.monotonic()
 for ix,(s,im) in enumerate(plan):
  f=D/'rows'/('%03d.npz'%ix);seal=f.with_suffix('.sha256')
  if f.exists() and seal.exists():assert digest(f)==seal.read_text().strip();continue
  if f.exists():raise RuntimeError('unsealed asset; do not overwrite:'+str(f))
  assert Path(im['file_name']).name==im['file_name']
  src=R/'datasets/Train2000';rgb=cv2.imread(str(src/'visible'/im['file_name']));ir=cv2.imread(str(src/'infrared'/im['file_name']))
  assert rgb is not None and ir is not None and rgb.shape==ir.shape
  H,W=rgb.shape[:2];assert (W,H)==(im['width'],im['height']);gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY); ir=np.rint(ir.mean(2)).astype(np.uint8)
  core=cv2.erode(cv2.morphologyEx((ir>8).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)),np.ones((9,9),np.uint8));V=cv2.integral(core,sdepth=cv2.CV_64F);Y=cv2.integral(gray,sdepth=cv2.CV_64F)
  arows=by[im['id']];cl=[]; occ=np.zeros((H,W),np.uint8)
  for o in arows:
   x,y,w,hg=o['bbox'];b=(max(0,math.floor(x)),max(0,math.floor(y)),min(W,math.ceil(x+w)),min(H,math.ceil(y+hg)))
   if area(b)<=0:continue
   cl.append((o,b));occ[b[1]:b[3],b[0]:b[2]]=1
  G=cv2.integral(occ,sdepth=cv2.CV_64F); reasons=Counter();dd=[]
  for o,b in cl:
   x,y,X,Z=b;ww=X-x;hh=Z-y;e=window(b)
   if min(ww,hh)<4:reasons['under4']+=1;continue
   if not bounded(e,W,H):reasons['edge']+=1;continue
   if sm(V,e)!=area(e):reasons['invalid_target']+=1;continue
   rects={(round(xx),round(yy)) for xx in np.linspace(0,W-ww,16) for yy in np.linspace(0,H-hh,16)}
   rects|={(x+dx*ww*2,y+dy*hh*2) for dx in [-1,0,1] for dy in [-1,0,1] if dx or dy}
   lum=sm(Y,b)/area(b);cand=[]
   for xx,yy in sorted(rects):
    c=(xx,yy,xx+ww,yy+hh);ext=window(c)
    if not bounded(ext,W,H) or sm(G,ext)>0 or sm(V,ext)!=area(ext):continue
    dl=abs(sm(Y,c)/area(c)-lum);cand.append((dl,((xx-x)/W)**2+((yy-y)/H)**2,c))
   if not cand:reasons['no_clean_neighbor']+=1;continue
   dl,_,c=min(cand)
   if dl>8:reasons['lum_mismatch']+=1;continue
   rgb1,contrast=desc(rgb,b);rgb0,_=desc(rgb,c);ir1,_=desc(ir,b);ir0,_=desc(ir,c);g1,_=desc(gray,b);g0,_=desc(gray,c)
   dd.append(dict(aid=o['id'],cls=o['category_id'],area=area(b),rgb=rgb1-rgb0,ir=ir1-ir0,gray=g1-g0,irt=ir1,irb=ir0,rgbt=g1,rgbb=g0,lumdiff=dl,contrast=contrast,flip=1 if int(h(im['file_name'],o['id'],'order')[-4:],16)%2 else -1))
  vals={k:np.asarray([u[k] for u in dd]) for k in dd[0]} if dd else {}
  with f.with_suffix('.partial').open('xb') as fp:
   np.savez_compressed(fp,idx=ix,scene=s,counts=json.dumps(reasons),n_gt=len(cl),**vals);fp.flush();os.fsync(fp.fileno())
  f.with_suffix('.partial').replace(f);seal.write_text(digest(f)+'\n')
  print(json.dumps(dict(idx=ix,usable=len(dd),gt=len(cl),elapsed=time.monotonic()-tic,rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),flush=True)
if __name__=='__main__':
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('envs/fusion/bin/python')
 ex()
