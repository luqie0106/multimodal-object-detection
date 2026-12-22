"""Only opens A annotations, previously sealed label-free B roster and Train1400-only visual/native assets."""
import os,sys,hashlib,json,resource,time
from pathlib import Path
from collections import defaultdict
import numpy as np
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-window-mass-1222';sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,save,load
P=R/'runs/research/dot62-sensor-fst-20261221a'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
def h(s):return hashlib.sha256(('46:mass:'+s).encode()).hexdigest()
def read(p,d):assert sha(p)==d;return load(p)
def ij(x,y):return min(5,max(0,int(6*y))),min(7,max(0,int(8*x)))
def run():
 start=time.monotonic();cpu=time.process_time()
 a=read(R/'runs/research/c3r-20261214a/A.json','69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665');groups=read(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')['scene_groups']
 br=load(V/'dot-exemplar-final-1222/blind-images.json');B=sorted(Path(r['file']).stem for r in br);allA=defaultdict(list)
 for im in a['images']:
  n=Path(im['file_name']).stem;allA[groups[n]].append(n)
 A=sorted(min(ns,key=h) for ns in allA.values());assert len(A)==318 and len(B)==700 and not set(allA)&{groups[n] for n in B}
 raw=R/'.e02-split/multimodal_train_70.txt';assert sha(raw)=='096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9';names=[Path(x.replace(chr(92),'/')).stem for x in raw.read_text('utf-8-sig').splitlines() if x.strip()]
 assert len(set(names))==1400 and set(names)==set(B)|{n for x in allA.values() for n in x}
 sealed=read(P/'source-seal.json','7f4ba439efcf2bba3b058f3fad35bf7cedb0eb2ffb9b20b1d80e51e08199c43a')['cache_files']
 X={};selected=set(A+B)
 for lo in range(0,1400,20):
  f=P/'cache'/f'patch-{lo}.npz';assert sha(f)==sealed[f.name]
  with np.load(f,allow_pickle=False) as data:
   assert list(data['stems'])==names[lo:lo+20];v=data['x'];assert v.shape==(20,18,32,384)
   for i,n in enumerate(names[lo:lo+20]):
    if n in selected:X[n]=v[i].reshape(6,3,8,4,384).mean(axis=(1,3),dtype=np.float32)
 yi=np.zeros((len(A),6,8,12),np.int16);maps={s:i for i,s in enumerate(A)};imgs={im['id']:im for im in a['images']}
 for r in a['annotations']:
  if r['iscrowd']:continue
  im=imgs[r['image_id']];n=Path(im['file_name']).stem
  if n not in maps:continue
  x,y,w,hh=r['bbox'];u,v=ij((x+w/2)/im['width'],(y+hh/2)/im['height']);yi[maps[n],u,v,r['category_id']]+=1
 f=np.stack([X[n] for n in A]);co=f.reshape(-1,3,2,4,2,384).mean((2,4));yc=yi.reshape(-1,3,2,4,2,12).sum((2,4))
 # Features and raw targets identical units per fine-cell area at both scales.
 fs=[f.reshape(-1,384),co.reshape(-1,384)];mu=sum(np.mean(x,0)/2 for x in fs);sd=np.sqrt(sum(np.mean((x-mu)**2,0)/2 for x in fs)).clip(1e-4)
 xs=[(x-mu)/sd for x in fs];ys=[np.concatenate([yi.reshape(-1,12),np.minimum(1,yi).reshape(-1,12)],1),np.concatenate([yc.reshape(-1,12),np.minimum(1,yc).reshape(-1,12)],1)/4]
 b0=sum(z.mean(0)/2 for z in ys);G=sum(x.T@x/(2*len(x)) for x in xs);G+=.1*np.eye(384)
 W=np.linalg.solve(G,sum(x.T@(z-b0)/(2*len(x)) for x,z in zip(xs,ys))).astype(np.float32)
 pred=np.stack([np.maximum(0,((X[n]-mu)/sd)@W+b0).astype(np.float16) for n in B]);prior=np.mean(yi,0).astype(np.float16);del X,f,co,fs,xs,G
 old=read(R/'runs/research/r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc')['rows'];assert set(old)==set(B)
 high=np.zeros((700,6,8,12),np.int16);low=np.zeros_like(high,dtype=np.float32)
 for i,n in enumerate(B):
  rows=np.asarray(old[n],float)
  for c in range(12):
   q=rows[(rows[:,0]==c)&(rows[:,3]>0)&(rows[:,4]>0)&(rows[:,5]>=.001)];q=q[np.argsort(-q[:,5],kind='stable')];xy1=q[:,1:3]-q[:,3:5]/2;xy2=q[:,1:3]+q[:,3:5]/2;ar=q[:,3]*q[:,4];used=np.zeros(len(q),bool)
   for j,row in enumerate(q):
    if used[j]:continue
    yy,xx=ij(row[1],row[2]);high[i,yy,xx,c]+=int(row[-1]>=.5);low[i,yy,xx,c]+=row[-1]
    ov=np.maximum(0,np.minimum(xy2[j],xy2)-np.maximum(xy1[j],xy1)).prod(1);used|=ov/np.maximum(1e-12,ar[j]+ar-ov)>.7
 path=D/'blind-mass.npz';assert not path.exists()
 np.savez_compressed(path,frames=B,T=pred[:,:,:,:12],C=pred[:,:,:,12:],L=low.astype(np.float16),D=high,G=prior,A_fine_multiple=int((yi>1).sum()),A_large_multiple=int((yc>1).sum()))
 assert path.stat().st_size<4*1024**2
 save(D/'seal.json',{'sha':sha(path),'blind_src':sha(Path(__file__)),'A':318,'B':700,'A_scenes_sha':h('|'.join(A)),'B_inputs_sha':sha(V/'dot-exemplar-final-1222/blind-images.json'),'raw_MB_approx':sum((P/'cache'/f'patch-{j}.npz').stat().st_size for j in range(0,1400,20))/1e6,'size':path.stat().st_size})
 print('cpu',time.process_time()-cpu,'wall',time.monotonic()-start,'rss_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':run()
