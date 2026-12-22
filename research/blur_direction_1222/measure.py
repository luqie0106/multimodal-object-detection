"""Frozen image-only edge-spread anisotropy. Fit two spatially disjoint checkerboard tile sets independently."""
from pathlib import Path
import os,sys,hashlib,json,time,resource,collections
import numpy as np,cv2
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/blur'
assert Path.cwd()==R and os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(R/'runs/research/dot62-blank-search-20261221'));from census import load
cv2.setNumThreads(1)
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sset():
 sc=load('S')['scene_groups'];p=R/'runs/research/c3r-20261214a/B.txt';assert sh(p)=='c3db56cf1475eebc3890e989c66e6aecd8bbe5a4c73a74edb5eca79a60e7253c'; gr=collections.defaultdict(list)
 key=lambda s:hashlib.sha256(('tokencut46|'+s).encode()).digest()
 for s in p.read_text().splitlines():gr[str(sc[s])].append(s)
 return [min(gr[k],key=key) for k in sorted(gr,key=key)[:192]],sc
def work(im):
 H,W=im.shape;f=im.astype(np.float32);sm=cv2.GaussianBlur(f,(3,3),.7)
 dx=cv2.Sobel(sm,cv2.CV_32F,1,0,ksize=3);dy=cv2.Sobel(sm,cv2.CV_32F,0,1,ksize=3)
 xx=cv2.blur(dx**2,(5,5));yy=cv2.blur(dy**2,(5,5));xy=cv2.blur(dx*dy,(5,5));co=np.sqrt((xx-yy)**2+4*xy**2)/(1e-8+xx+yy);score=(dx**2+dy**2)*(co>.85)
 records=[]
 for i,y in enumerate(range(8,H-28,26)):
  for j,x in enumerate(range(8,W-28,26)):
   sub=score[y:y+24,x:x+24];r,c=np.unravel_index(sub.argmax(),sub.shape)
   if sub[r,c]<32**2:continue
   r+=y;c+=x
   n=np.hypot(dx[r,c],dy[r,c]);vx=float(dx[r,c]/n);vy=float(dy[r,c]/n);records.append((r,c,vx,vy,(i+j)%2))
 if not records:return None
 rr,cc,vx,vy,k=np.array(records).T;offs=np.arange(-6,6.25,.25);prof=cv2.remap(f,(cc[:,None]+vx[:,None]*offs).astype('f'),(rr[:,None]+vy[:,None]*offs).astype('f'),cv2.INTER_LINEAR)
 # A monotone step and nearby edge required. Width from the central 80% of signed gradient mass.
 dd=np.diff(prof,axis=1);pos=np.maximum(dd,0);s=pos.sum(1);valid=(s>32)&((dd.sum(1)/np.maximum(s,1))>.80);cum=np.cumsum(pos,axis=1)/np.maximum(s[:,None],1)
 q1=np.argmax(cum>=.1,axis=1);q9=np.argmax(cum>=.9,axis=1);q5=np.argmax(cum>=.5,axis=1);ww=(q9-q1)*.25
 valid &= (q1>0)&(q9<46)&(abs(offs[q5])<1.5)
 ang=np.arctan2(vy,vx);idx=np.floor((ang%np.pi)/np.pi*8).astype(int)%8
 def half(m):
  # Each angle bin has equal weight so dominant horizontal/vertical scene texture cannot change frequency weighting.
  fixed=np.arange(8)*np.pi/8+np.pi/16;med=np.array([np.median(ww[m&(idx==a)]**2) if (m&(idx==a)).sum()>=3 else np.nan for a in range(8)])
  ok=np.isfinite(med);X=np.c_[np.ones(8),np.cos(2*fixed),np.sin(2*fixed)]
  if ok.sum()<6:return None
  coef=np.linalg.lstsq(X[ok],med[ok],rcond=None)[0];return [*coef.tolist(),int(m.sum()),int(ok.sum())]
 return [half(valid),half(valid&(k==0)),half(valid&(k==1))]
def run():
 names,sc=sset();t=time.monotonic();b={};pos={}
 for i,s in enumerate(names):
  paths=list((R/'datasets/Train2000/visible').glob(s+'.*'));assert len(paths)==1
  im=cv2.resize(cv2.imread(str(paths[0]),0),(1024,576),interpolation=cv2.INTER_AREA);b[s]=work(im)
  if i<32:
   K=np.ones((1,9),np.float32)/9;pos[s]=[work(cv2.filter2D(im,-1,k)) for k in [K,K.T]]
 print('images',len(b),'synth',len(pos),flush=True)
 with (D/'blind.private.json').open('x') as fp:json.dump(dict(arms=b,positive=pos),fp,allow_nan=False)
 def out(a):
  mat=[];pair=[]
  for s in names:
   v=b[s]
   if not v or v[0] is None:continue
   if all(k is not None for k in v[1:]):
    q=np.array(v[1:])[:,1:3];n=np.linalg.norm(q,axis=1);pair.append(np.dot(q[0],q[1])/(n[0]*n[1]+1e-8))
   if s not in pos:continue
   for k,z in enumerate(pos[s]):
    if z and z[0]:
     delta=np.array(z[0][1:3])-np.array(v[0][1:3]);correct=(1 if k==0 else -1)*delta[0]/(np.linalg.norm(delta)+1e-8);mat.append([k,correct])
  a=np.array(mat);return dict(real_independent_halves=len(pair),within30deg=int(np.sum(np.array(pair)>=.5)),median_cos2=float(np.median(pair)),positive_valid=len(a),positive_within30deg=int(np.sum(a[:,1]>=.5)),per_axis=[[int(np.sum(a[:,0]==k)),int(np.sum((a[:,0]==k)&(a[:,1]>=.5)))] for k in [0,1]])
 doc=dict(images=len(b),source=sh(Path(__file__)),seal=sh(D/'blind.private.json'),gt_or_detector_loaded=False,fixed_protocol='raw192 hashes; 8 equally weighted bins; 9px +/- directed linear positive controls',metrics=out(b),cpu_s=time.process_time(),wall_s=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with (D/'blind.json').open('x') as fp:json.dump(doc,fp,indent=1,allow_nan=False)
if __name__=='__main__':run()
