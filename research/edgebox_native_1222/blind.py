import os,json,gzip,hashlib,time,resource
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-edges-native-1222';R=Path.home()/'projects/mmd'
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):
 b=json.dumps(x,allow_nan=False,separators=(',',':')).encode(); b=gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b
 t=p.with_suffix('.partial')
 with t.open('xb') as fp:fp.write(b);fp.flush();os.fsync(fp.fileno())
 assert not p.exists();t.replace(p)
def main():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==R and cv.__version__=='4.11.0';cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
 mod=json.loads((D/'donor.json').read_bytes());f=D/'model.yml.gz';assert sh(f)==mod['model_sha256']
 forest=cv.ximgproc.createStructuredEdgeDetection(str(f));edge=cv.ximgproc.createEdgeBoxes();edge.setMaxBoxes(100)
 rost=json.loads((D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes()); seen={}
 for im in sorted(rost['images'],key=lambda z:hashlib.sha256(('46|'+z['file_name']).encode()).digest()):seen.setdefault(str(rost['scenes'][Path(im['file_name']).stem]),im)
 imgs=list(seen.values())[:96];h={};t0=time.monotonic();(D/'B').mkdir(exist_ok=True)
 for i,im in enumerate(imgs):
  s=Path(im['file_name']).stem;f=D/'B'/(s+'.json.gz')
  if not f.exists():
   with Image.open(R/'datasets/Train2000/visible'/im['file_name']) as x:
    assert x.size==(im['width'],im['height']);w,hh=x.size;k=min(1,1024/max(x.size));w,hh=round(w*k),round(hh*k);rgb=np.asarray(x.convert('RGB').resize((w,hh),Image.Resampling.BILINEAR),dtype=np.float32)/255.
   mag=forest.detectEdges(rgb);ori=forest.computeOrientation(mag);nms=forest.edgesNms(mag,ori)
   def run(o):
    b,v=edge.getBoundingBoxes(nms,o)
    return [[int(x),int(y),int(w),int(h),float(p)] for (x,y,w,h),p in zip(b,np.asarray(v).reshape(-1))]
   t=run(ori);u=run(np.roll(ori,w//2,axis=1));n=min(len(t),len(u),100)
   put(f,{'stem':s,'size':[w,hh],'counts_pre_equal':[len(t),len(u)],'T':t[:n],'S':u[:n]})
  h[s]=sh(f)
  if (i+1)%16==0:print(i+1,flush=True)
 put(D/'blind.json',{'scenes':96,'labels_seen':False,'shards':h,'model_sha256':mod['model_sha256'],'wheel_sha256':mod['wheel_sha256'],'wall':time.monotonic()-t0,'cpu_s':time.process_time(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
if __name__=='__main__':main()
