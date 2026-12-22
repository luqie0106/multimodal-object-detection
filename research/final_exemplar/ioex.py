import os,hashlib,sys,json,resource
from pathlib import Path
import numpy as np,cv2 as cv
cv.setNumThreads(1);cv.setRNGSeed(46)
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-exemplar-final-1222';R=Path.home()/'projects/mmd'; assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('envs/fusion/bin/python')
def h(*v):return hashlib.sha256('|'.join(str(w) for w in (46,*v)).encode()).hexdigest()
def dig(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def put(f,data):
 if isinstance(data,bytes):b=data
 else:b=json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
 if f.exists():assert f.read_bytes()==b;return
 tmp=f.with_suffix('.pending')
 with tmp.open('xb') as p:p.write(b);p.flush();os.fsync(p.fileno())
 assert tmp.read_bytes()==b;tmp.replace(f)
def cc():
 sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'));import census;return census
def features(name):
 assert Path(name).name==name
 r=cv.imread(str(R/'datasets/Train2000/visible'/name),cv.IMREAD_GRAYSCALE);w=r.shape[1];hg=r.shape[0];sc=1024/max(hg,w)
 im=cv.resize(r,(round(w*sc),round(hg*sc)),interpolation=cv.INTER_AREA)
 kp,ds=cv.SIFT_create(nfeatures=1600).detectAndCompute(im,None)
 seen=set();choice=[]
 for i in sorted(range(len(kp)),key=lambda i:(-kp[i].response,*kp[i].pt,kp[i].angle)):
  k=kp[i];xy=tuple(round(float(t)*2)/2 for t in k.pt)
  if xy in seen:continue
  seen.add(xy);choice.append(i)
  if len(choice)>=1600:break
 points=np.array([[*kp[i].pt,kp[i].size,kp[i].angle] for i in choice],np.float32).reshape(-1,4)
 return points,(ds[choice].astype(np.float32) if len(choice) else np.empty((0,128),np.float32)),im.shape,(w,hg)
