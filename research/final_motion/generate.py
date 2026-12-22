"""Blind candidate export: no annotations, detector weights, prior boxes or scoring imports."""
from common import *
import cv2 as cv
from collections import defaultdict,Counter
import time,resource
cv.setNumThreads(1);cv.setRNGSeed(46)
def estimate(u,v):
 a,da=u;b,db=v
 if da is None or db is None or min(len(da),len(db))<20:return
 bf=cv.BFMatcher(cv.NORM_HAMMING)
 def ratio(d,r):return {(m.queryIdx,m.trainIdx) for m,n in bf.knnMatch(d,r,k=2) if m.distance<.75*n.distance}
 p=sorted(ratio(da,db)&{(j,i) for i,j in ratio(db,da)})
 if len(p)<20:return
 aa=a[[i for i,j in p]];bb=b[[j for i,j in p]]
 mat,m=cv.estimateAffinePartial2D(aa,bb,method=cv.RANSAC,ransacReprojThreshold=2.5,maxIters=800,confidence=.99)
 if mat is None:return
 ok=m.ravel().astype(bool)
 if ok.sum()<16 or ok.mean()<.5 or not (.55<=np.sqrt(np.linalg.det(mat[:,:2]))<=1.8):return
 if min(cv.contourArea(cv.convexHull(arr[ok]))/(W*H) for arr in [aa,bb])<.08:return
 return mat
def regions(score,valid,mask):
 k=np.ones((3,3),np.uint8)
 mask=cv.morphologyEx(cv.morphologyEx(mask.astype(np.uint8),cv.MORPH_OPEN,k),cv.MORPH_CLOSE,k)
 mask[~valid]=0
 nb,lab,stats,_=cv.connectedComponentsWithStats(mask,connectivity=8)
 boundary=valid.astype(np.uint8)-cv.erode(valid.astype(np.uint8),k,borderType=cv.BORDER_CONSTANT,borderValue=0)
 bad=set(np.unique(lab[boundary>0]));sm=np.bincount(lab.ravel(),score.ravel(),minlength=nb);q=[]
 for i,(x,y,w,h,area) in enumerate(stats[1:],start=1):
  if i in bad or area<12 or min(w,h)<3 or w*h>.4*W*H:continue
  q.append([float(sm[i]/np.sqrt(area)),float(x)/W,float(y)/H,float(x+w)/W,float(y+h)/H])
 return sorted(q,key=lambda z:(-z[0],z[1:]))[:100]
def compute(t,s,mat):
 warp=cv.warpAffine(s,mat,(W,H),flags=cv.INTER_LINEAR)
 v0=cv.warpAffine(np.ones((H,W),np.uint8),mat,(W,H),flags=cv.INTER_NEAREST)
 valid=cv.erode(v0,np.ones((17,17),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0).astype(bool)
 if valid.sum()<4096:return [],[],0
 # Fill invalid peer pixels using target so the residual does not learn warp padding.
 warp[v0==0]=t[v0==0]
 flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(t,warp,None)
 flow-=np.median(flow[valid],axis=0);score=np.linalg.norm(flow,axis=-1)
 med=np.median(score[valid]);mad=np.median(abs(score[valid]-med));mask=valid&(score>max(1.25,med+3*1.4826*mad))
 n=int(mask.sum()); grad=np.hypot(cv.Sobel(t,cv.CV_32F,1,0),cv.Sobel(t,cv.CV_32F,0,1))
 ix=np.flatnonzero(valid);ix=ix[np.lexsort((ix,-grad.flat[ix]))[:n]]
 bg=np.zeros_like(valid);bg.flat[ix]=True
 return regions(score,valid,mask),regions(grad,valid,bg),int(valid.sum())
def main():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
 plan=json.loads((D/'input-image-list.json').read_text());tic=time.monotonic();aggreg={}
 for split in 'AB':
  scenes=defaultdict(list)
  for name,s in plan[split].items():scenes[s].append(name)
  rdir=D/split;rdir.mkdir(exist_ok=True)
  for j,(s,allfn) in enumerate(sorted(scenes.items())):
   fs=sorted(allfn); cache={};thumb={};kp={}
   orb=cv.ORB_create(nfeatures=500,edgeThreshold=15,fastThreshold=10)
   sl=rdir/(hashlib.sha256(s.encode()).hexdigest()[:16]+'.json')
   if sl.exists():assert set(json.loads(sl.read_text())['rows'])==set(fs);continue
   q={}
   if len(fs)>1:
    for name in fs:
     f=R/'datasets/Train2000/visible'/name;assert Path(name).name==name
     im=cv.resize(cv.imread(str(f),cv.IMREAD_REDUCED_GRAYSCALE_2),(W,H),interpolation=cv.INTER_AREA)
     cache[name]=im;thumb[name]=cv.resize(im,(16,12),interpolation=cv.INTER_AREA).astype(np.float32)
     points,ds=orb.detectAndCompute(im,None);kp[name]=np.array([k.pt for k in points],np.float32),ds
   for name in fs:
    q[name]={'T':[],'G':[],'ref':None}
    pool=sorted((fn for fn in fs if fn!=name and np.abs(thumb[fn]-thumb[name]).mean()>=2.),key=lambda k:(np.mean((thumb[k]-thumb[name])**2),k))[:4]
    for fn in pool:
     mat=estimate(kp[fn],kp[name])
     if mat is None:continue
     T,G,valid=compute(cache[name],cache[fn],mat)
     q[name]={'T':T,'G':G,'ref':fn,'validpixels':valid,'affine':mat.tolist()};break
   put(sl,dict(scene=s,rows=q))
   if j%50==0:print(split,j,'of',len(scenes),round(time.monotonic()-tic,2),flush=True)
  files=sorted(rdir.glob('*.json'));aggreg[split]={'images':700,'scenes':len(files),'sha':{f.name:digest(f) for f in files}}
 put(D/'sealed-before-annotations.json',dict(splits=aggreg,source_sha=digest(Path(__file__)),manifest_sha=digest(D/'input-image-list.json')))
 print('SEALED',time.monotonic()-tic,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
if __name__=='__main__':main()
