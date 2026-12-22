"""Independent no-seed connected proposals at 1024×576, no train/test labels at decode."""
import os,sys,time,json,gzip,hashlib,resource
from pathlib import Path
from collections import Counter,defaultdict
import cv2,numpy as np
cv2.setNumThreads(1)
ROOT=Path.home()/'projects/mmd'; P=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/regions';assert Path.cwd()==ROOT and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(ROOT/'runs/research/dot62-blank-search-20261221'))
from census import load,xy,iou
from relation import getdb
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pub(path,val):
 assert not path.exists();t=path.with_suffix('.tmp')
 with t.open('wb') as f:f.write(val);f.flush();os.fsync(f.fileno())
 os.link(t,path);t.unlink()
def st(sel):
 def key(s):return hashlib.sha256(('tokencut46|'+s).encode()).digest()
 sc=load('S')['scene_groups']; p=ROOT/'runs/research/c3r-20261214a/B.txt'
 assert sh(p)=='c3db56cf1475eebc3890e989c66e6aecd8bbe5a4c73a74edb5eca79a60e7253c'
 by=defaultdict(list)
 for s in p.read_text().splitlines():by[str(sc[s])].append(s)
 return [min(by[g],key=key) for g in sorted(by,key=key)[:sel]],sc
def proposals(s):
 rr=list((ROOT/'datasets/Train2000/visible').glob(s+'.*'));assert len(rr)==1
 a=cv2.imread(str(rr[0]),cv2.IMREAD_GRAYSCALE);assert a is not None
 im=cv2.resize(a,(1024,576),interpolation=cv2.INTER_AREA)
 ms=cv2.MSER_create(5,9,32768,.25,.20);regions,boxes=ms.detectRegions(im)
 H,W=im.shape; items=[]
 for pixels,(x,y,w,h) in zip(regions,boxes):
  if w<3 or h<3 or w/h>8 or h/w>8 or w>=W or h>=H:continue
  # Ties stable. Contrast inside elliptic component and immediately adjacent 1px ring.
  x0=max(0,x-1);y0=max(0,y-1);x1=min(W,x+w+1);y1=min(H,y+h+1)
  mm=np.zeros((y1-y0,x1-x0),np.uint8);xx,yy=pixels.T;mm[yy-y0,xx-x0]=1
  ring=cv2.dilate(mm,np.ones((3,3),np.uint8))-mm
  if not ring.any():continue
  patches=im[y0:y1,x0:x1]; contrast=abs(float(patches[ring!=0].mean())-float(im[yy,xx].mean()))
  score=contrast*np.sqrt(len(xx)/(w*h))
  items.append([x/W,y/H,(x+w)/W,(y+h)/H,score])
 if not items:return 0,np.zeros((0,5))
 # Fixed class-agnostic suppression of nearly-identical adjacent component levels; no tuning.
 r=np.asarray(items); order=np.lexsort((r[:,3],r[:,2],r[:,1],r[:,0],-r[:,4]));sel=[]
 while len(order) and len(sel)<100:
  j=order[0];sel.append(j);order=order[1:];order=order[iou(r[j:j+1,:4],r[order,:4])[0]<=.8]
 return len(items),r[sel]
def blind():
 names,sc=st(192);s0=time.monotonic();raw={};counts={};scenes=[str(sc[n]) for n in names];assert len(set(scenes))==len(names)
 for i,n in enumerate(names):
  k,src=proposals(n);raw[n]=src;counts[n]=k
  if (i+1)%32==0:print('blind',i+1,round(time.monotonic()-s0,1),flush=True)
 # Neighbor other scene by frozen hash order, same candidate count per image, identical pool of reference scenes.
 out={}
 for i,n in enumerate(names):
  t=raw[n];nxt=raw[names[(i+1)%len(names)]];L=min(len(t),len(nxt));t=t[:L].copy();r=nxt[:L].copy()
  # Shuffle current image centres among its own boxes; preserve widths, heights, scores, leave every box inside.
  # Cyclic centres assigned without self; if a box hits frame, translate minimally, never rescale it.
  c=(t[:,:2]+t[:,2:4])/2;wh=t[:,2:4]-t[:,:2];ctl=t.copy()
  ll=np.maximum(0,np.minimum(1-wh,c[(np.arange(L)+max(1,L//2))%max(1,L)]-wh/2));ctl[:,:2]=ll;ctl[:,2:4]=ll+wh
  out[n]=dict(T=t.tolist(),same_image_center_permutation=ctl.tolist(),cross_scene=r.tolist())
 f=P/'candidates.private.json.gz';pub(f,gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0))
 pub(P/'blind.json',json.dumps(dict(arms=['T','same_image_center_permutation','cross_scene'],images=len(names),old_streams_read=False,gt_read=False,native_count=sum(counts.values()),retained=sum(len(v['T']) for v in out.values()),sha=sh(f),source=sh(Path(__file__)),wall_s=time.monotonic()-s0,cpu_s=time.process_time(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2).encode())
def eval():
 p=P/'candidates.private.json.gz';assert sh(p)==json.loads((P/'blind.json').read_bytes())['sha']
 rows=json.loads(gzip.decompress(p.read_bytes()));names,sc=st(192);assert set(rows)==set(names)
 B=load('B');gt=getdb(B);old=(load('F')['rows'],load('R'),load('D'));cs=Counter();cc=defaultdict(Counter);ss=defaultdict(set)
 def ct(k,m,c,s):
  cs[k]+=int(m.sum());cc[k].update(c[m].astype(str));ss[k].update([s] if m.any() else [])
 for n in names:
  z=gt[n]; y=xy(z[:,1:]); cls=z[:,0].astype(int)
  g=np.concatenate([np.asarray(o[n]) for o in old]);g=g[(g[:,3]>0)&(g[:,4]>0)];bb=iou(y,xy(g[:,1:5])).max(1) if len(g) else np.zeros(len(y))
  for cap in [20,100]:
   scores={}
   for arm,bks in rows[n].items():
    bbx=np.asarray(bks)[:cap,:4]; scores[arm]=iou(y,bbx).max(1) if len(bbx) else np.zeros(len(y))
   for th in [.5,.75,.85,.9,.95]:
    for grp,m in [('all',np.ones(len(y),bool)),('oldbelow',bb<th),('strict_missing50',bb<.5)]:
     k=f'{cap}/{th}/{grp}/';ct(k+'base',m,cls,str(sc[n]))
     for arm,g in scores.items():ct(k+arm,m&(g>=th),cls,str(sc[n]))
     ct(k+'T_only',m&(scores['T']>=th)&(scores['same_image_center_permutation']<th)&(scores['cross_scene']<th),cls,str(sc[n]))
 pub(P/'result.json',json.dumps(dict(counts=dict(cs),classes={k:dict(v) for k,v in cc.items()},n_scenes={k:len(v) for k,v in ss.items()},source=sh(Path(__file__)),blind_sha=sh(P/'blind.json'),official_mAP=None,has_class_scores=False),indent=2).encode())
if __name__=='__main__':{'blind':blind,'score':eval}[sys.argv[1]]()
