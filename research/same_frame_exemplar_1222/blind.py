"""CPU native blind full-frame remaining-instance generation. Do not import scorer."""
import os,sys,json,hashlib,time,resource
from pathlib import Path
import numpy as np,cv2 as cv
from functools import lru_cache
from collections import defaultdict
R=Path.home()/'projects/mmd'; V=Path.home()/'.local/share/mmd-q-ssd-20261221'
D=V/'astra-intra-exemplar-b96-1222'; P=V/'dot-pose-final-1222'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
cv.setNumThreads(1);cv.ocl.setUseOpenCL(False);sys.path.insert(0,str(P))
from freeze import sha,load,save
def fit(img,w,h):return cv.resize(img,(w,h),interpolation=cv.INTER_AREA if w<img.shape[1] or h<img.shape[0] else cv.INTER_LINEAR)
@lru_cache(maxsize=4)
def image(n):
 assert Path(n).name==n
 im=cv.imread(str(R/'datasets/Train2000/visible'/n),cv.IMREAD_GRAYSCALE);h,w=im.shape
 k=640/max(w,h);return fit(im,round(w*k),round(h*k))
def iou(a,b):
 l,t,r,d=a;L,T,R,B=b;v=max(0,min(r,R)-max(l,L))*max(0,min(d,B)-max(t,T))
 return v/((r-l)*(d-t)+(R-L)*(B-T)-v)
def seed(n,rows):
 im=image(n);h,w=im.shape;all=[]
 for row in sorted(rows,key=lambda r:-r[-1]):
  c,x,y,bw,bh,p=row
  if p<.5:break
  box=(max(0,round((x-bw*.5)*w)),max(0,round((y-bh*.5)*h)),min(w,round((x+bw*.5)*w)),min(h,round((y+bh*.5)*h)))
  l,t,r,b=box
  if min(r-l,b-t)<8 or any(iou(box,v[1])>.5 for v in all):continue
  all.append((int(c),box,float(p),np.array([np.log((r-l)/w),np.log((b-t)/h),p])))
  if len(all)==4:break
 return all
def getbank(tag,roster):
 f=R/'runs/research/r19-lf-e0-20261215a/inputs'/f'{tag}.json'
 assert sha(f)=={'A':'3dfb41a913a1af941883112e6b0614a759f41bdd54c7e3cad455ad14cb11ee63','B':'75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'}[tag]
 rows=load(f)['rows'];return {a['file']:rows[Path(a['file']).stem] for a in roster}
def build():
 ac,bc=[load(P/f'roster-{s}.json') for s in 'AB'];assert len(ac)==len(bc)==96 and len({v['scene'] for v in bc})==96 and not {v['scene'] for v in ac}&{v['scene'] for v in bc}
 bank=getbank('A',ac);ref=defaultdict(list)
 for n,rows in bank.items():
  for i,(c,box,p,vec) in enumerate(seed(n,rows)):
   l,t,r,b=box;ref[c].append((n,i,image(n)[t:b,l:r].copy(),vec))
 del bank
 return bc,ref,getbank('B',bc)
def run(n,rows,ref):
 im=image(n);h,w=im.shape;out={k:[] for k in 'TXS'};stat=[0,0,0]
 for ix,(c,box,p,vec) in enumerate(seed(n,rows)):
  stat[0]+=1
  if not ref[c]:continue
  stat[1]+=1;l,t,r,b=box;don,aid,X,_=min(ref[c],key=lambda z:(float(np.sum((z[3]-vec)**2)),z[0],z[1]));T=im[t:b,l:r]
  rng=np.random.default_rng(int.from_bytes(hashlib.sha256(('46:'+n+':'+str(ix)).encode()).digest()[:8],'big'));perm=rng.permutation(16)
  for sc in [.75,1,4/3]:
   W=4*max(1,round((r-l)*sc/4));H=4*max(1,round((b-t)*sc/4))
   if W>w or H>h:continue
   u=fit(T,W,H);x=fit(X,W,H);s=u.reshape(4,H//4,4,W//4).transpose(0,2,1,3).reshape(16,H//4,W//4)[perm].reshape(4,4,H//4,W//4).transpose(0,2,1,3).reshape(H,W)
   if min(np.std(k) for k in (u,x,s))==0:continue
   # Any positive intersection with source seed excludes destination in all arms.
   y0,y1=max(0,t-H+1),min(h-H+1,b);x0,x1=max(0,l-W+1),min(w-W+1,r)
   if (y1-y0)*(x1-x0)==(h-H+1)*(w-W+1):continue
   stat[2]+=1
   for arm,patch in zip('TXS',(u,x,s)):
    response=cv.matchTemplate(im,patch,cv.TM_CCOEFF_NORMED);response[y0:y1,x0:x1]=-np.inf
    _,m,_,(xk,yk)=cv.minMaxLoc(response);assert np.isfinite(m) and iou(box,(xk,yk,xk+W,yk+H))==0
    out[arm].append([c,p*(1+max(-1,min(1,m)))/2,xk/w,yk/h,(xk+W)/w,(yk+H)/h,l/w,t/h,r/w,b/h,ix,sc])
 return {'name':n,'arms':out,'seed_paired_scale':stat}
def main():
 start=time.monotonic();cpu=time.process_time();cap=int(sys.argv[1]);assert cap in (32,96);ro,ref,bank=build();ids={}
 for v in ro[:cap]:
  n=v['file'];f=D/'blind'/(Path(n).stem+'.json')
  if not f.exists():save(f,run(n,bank[n],ref))
  ids[n]=sha(f)
 save(D/f'seal-{cap}.json',{'shas':ids,'count':cap,'code':sha(Path(__file__)),'rosters':{s:sha(P/f'roster-{s}.json') for s in 'AB'},'nogt':True})
 print(json.dumps({'n':cap,'code':sha(Path(__file__)),'seal':sha(D/f'seal-{cap}.json'),'cpu':time.process_time()-cpu,'wall':time.monotonic()-start,'peak_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
if __name__=='__main__':main()
