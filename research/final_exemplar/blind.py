"""Blind B image local matching. No GT or baseline reader."""
from ioex import *
from collections import defaultdict
import time
def iou(a,b):
 lo=np.maximum(a[:2],b[:2]);up=np.minimum(a[2:],b[2:]);inter=np.maximum(0,up-lo).prod()
 return inter/max(1e-12,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)
def raw(mat,ww,hh,W,H,c,score):
 corners=np.array([[-ww/2,-hh/2],[ww/2,-hh/2],[-ww/2,hh/2],[ww/2,hh/2]])
 pts=corners@mat[:,:2].T+mat[:,2];lo=pts.min(0);hi=pts.max(0);a=lo.clip([0,0],[W,H]);b=hi.clip([0,0],[W,H])
 if min(b-a)<3 or np.prod(b-a)<.8*np.prod(hi-lo):return
 return [int(c),1.-float(np.exp(-score)),float(a[0]/W),float(a[1]/H),float(b[0]/W),float(b[1]/H)]
def prune(z):
 kept=[]
 for q in sorted(z,key=lambda q:(-q[1],q[0],*q[2:])):
  a=np.array(q[2:])
  if all(k[0]!=q[0] or iou(a,np.array(k[2:]))<.7 for k in kept):kept.append(q)
  if len(kept)>=100:break
 return kept
def main(out=D, manifest=D/'blind-images.json', expected=700):
 import ctypes,select
 if not (D/'fit.json').is_file() and len(sys.argv)>1:
  fd=ctypes.CDLL(None).pidfd_open(int(sys.argv[1]),0)
  if fd>=0:
   p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
 z=json.loads((D/'fit.json').read_text());assert z['archive_sha']==dig(D/'templates.npz')
 with np.load(D/'templates.npz') as f:ds,p,own,meta=[f[k].copy() for k in ('d','points','owner','meta')]
 perm=p.copy()
 for i,mm in enumerate(meta):
  ids=np.flatnonzero(own==i);rng=np.random.default_rng(int(h('S',int(mm[0]))[:16],16));perm[ids,:2]=p[rng.permutation(ids),:2]
 tree=cv.flann_Index(ds,dict(algorithm=1,trees=4))
 files=json.loads(manifest.read_text());assert len(files)==expected
 tic=time.monotonic();sh={}
 for j,im in enumerate(files):
  name=im['file'];f=out/'native'/(Path(name).stem+'.json')
  if f.exists():
   q=json.loads(f.read_text());assert q['name']==name;sh[f.name]=dig(f);continue
  loc,x,(H,W),_=features(name);matches=defaultdict(list)
  if len(loc):
   indices,dist=tree.knnSearch(x,8,params=dict(checks=64))
   for i,(idx,dd) in enumerate(zip(indices,dist)):
    tr=idx[0];others=np.flatnonzero(own[idx]!=own[tr])
    if not len(others):continue
    alt=dd[others[0]]
    if alt<=0:continue
    rat=np.sqrt(dd[0]/alt)
    if rat<.8:matches[int(own[tr])].append((float(rat),i,int(tr)))
  answers={'F':[],'T':[],'S':[]}
  for tid,m in sorted(matches.items()):
   seen=set();best=[]
   for ratio,i,tr in sorted(m):
    if tr not in seen:best.append((ratio,i,tr));seen.add(tr)
   _,c,ww,hh=meta[tid];ratio,i,tr=best[0];scale=loc[i,2]/p[tr,2];theta=np.deg2rad(loc[i,3]-p[tr,3]);co=np.cos(theta)*scale;si=np.sin(theta)*scale
   U=np.asarray([[co,-si],[si,co]]);M=np.column_stack([U,loc[i,:2]-U@p[tr,:2]])
   if .25<=scale<=4:
    v=raw(M,ww,hh,W,H,c,1.-ratio)
    if v:answers['F'].append(v)
   if len(best)<3:continue
   ids,ii,quality=np.array([r[2] for r in best]),np.array([r[1] for r in best]),np.array([1-r[0] for r in best])
   for arm,src in [('T',p),('S',perm)]:
    cv.setRNGSeed(46);M,mask=cv.estimateAffinePartial2D(src[ids,:2],loc[ii,:2],method=cv.RANSAC,ransacReprojThreshold=3.,maxIters=512,confidence=.99,refineIters=5)
    if M is None:continue
    ins=mask.ravel().astype(bool)
    if ins.sum()<3 or not (.25<=np.sqrt(np.linalg.det(M[:,:2]))<=4):continue
    if np.prod(np.ptp(src[ids[ins],:2],axis=0))<.05*ww*hh:continue
    v=raw(M,ww,hh,W,H,c,float(quality[ins].sum()))
    if v:answers[arm].append(v)
  put(f,dict(name=name,query_points=len(loc),source_templates_matched=len(matches),arms={k:prune(v) for k,v in answers.items()}));sh[f.name]=dig(f)
  if j%35==0:print(j,len(files),round(time.monotonic()-tic,1),flush=True)
 put(out/'sealed-before-labels.json',dict(n=len(sh),shards=sh,fit_sha=dig(D/'fit.json'),code=dig(Path(__file__)),implementation=dig(Path(__file__).with_name('ioex.py'))))
 print('SEALED',len(sh),time.monotonic()-tic,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
if __name__=='__main__':main()
