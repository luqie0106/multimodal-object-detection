"""No validation labels/teacher destinations. YOLO11n official whole frame reused; crops only."""
import os,sys,time,resource,gzip,json,hashlib
from pathlib import Path
import numpy as np
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-native-reobserve-1222';Z=V/'dot-dota-native-1222'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import load,save,sha
sys.path.insert(0,str(R));os.chdir(R)
P=V/'dot-pose-final-1222';MP={0:0,8:1,**{k:2 for k in range(14,24)},56:3,1:5,2:6,32:7}
def pin(p,h):assert sha(p)==h;return load(p)
def win(u,v,W,H):
 w=round(3*W/8);h=round(3*H/6);a=min(W-w,max(0,round((v+.5)*W/8-w/2)));b=min(H-h,max(0,round((u+.5)*H/6-h/2)));return (a,b,a+w,b+h)
def pick(rows,u,v,k,W,H,win0):
 a,b,_,_=win0
 for c,sc,x,y,X,Y in sorted(rows,key=lambda v:-v[1]):
  if MP.get(c)!=k:continue
  x=(x+a)/W;X=(X+a)/W;y=(y+b)/H;Y=(Y+b)/H
  if X<=x or Y<=y:continue
  if min(7,int((x+X)*4))==v and min(5,int((y+Y)*3))==u:return [k,sc,x,y,X,Y]
 return None
def main():
 start=time.monotonic();cpu=time.process_time();cap=int(sys.argv[1]);assert cap in (4,96) and os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
 ro=pin(P/'roster-B.json','36515acca760c77da9de745e4f0177920c7e3022f6c0980480b70a70742e51f0')
 if cap==96:
  se=load(D/'seal-partial-69.json');assert se['src']==sha(D/'blind.py')=='1e6de5d1d4864edaac067d0fc8f7eb1ca1f6adbde2353a6cb6eda00100894384' and len(se['raw'])==69
  present={q.name for q in (D/'shards').glob('*.gz')};assert present==set(se['raw'])
  for n,h in se['raw'].items():assert sha(D/'shards'/n)==h
 m=V/'astra-window-mass-1222/blind-mass.npz';assert sha(m)=='e42ff9e887ba7eac5ff2ded0ac44d51465630be4a17284f082496e686c80c0a8'
 with np.load(m,allow_pickle=False) as f:
  names=f['frames'].tolist();pr=f['L'].astype(float)-f['D'].astype(float)
 book={n:[(int(x//96),int(x//12%8),int(x%12)) for x in np.argsort(-z.ravel(),kind='stable')[:12] if int(x%12) in set(MP.values())][:2] for n,z in zip(names,pr)}
 rawpin=pin(Z/'before-labels.json','28c546503c078faf0514ea8af6a31a983e266a3a3f9723f7f43f6dc4256ce817')
 ids={Path(x['file']).stem for x in ro[:cap]};bank={}
 for f,h in rawpin['shards'].items():
  b=pin(Z/'shards'/f,h)
  for n,v in b.items():
   if n in ids:bank[n]=v
 assert set(bank)==ids
 oldwin=pin(R/'runs/research/z-roi-b700-20261216a/windows.json','6151413003bdd12b29b7d47504985eb985f061c09f4fe856472f9264e9890b29')['frames']
 ck=Z/'weights/yolo11n.pt';assert sha(ck)=='0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
 import cv2,torch
 from ultralytics import YOLO
 cv2.setNumThreads(1);torch.set_num_threads(1);model=YOLO(str(ck));assert model.names[0]=='person' and model.names[32]=='sports ball'
 def detect(img):
  result=model.predict(img,imgsz=640,rect=False,batch=1,device='cpu',half=False,augment=False,conf=.001,iou=.7,max_det=300,save=False,verbose=False)[0]
  b=result.boxes;return [[int(c),s,*v] for c,s,v in zip(b.cls.tolist(),b.conf.tolist(),b.xyxy.tolist())]
 receipt={};nproc=0;ncpu=time.process_time()
 for ir,rec in enumerate(ro[:cap]):
  n=Path(rec['file']).stem;dst=D/'shards'/(n+'.json.gz')
  if dst.exists():assert cap==96 and ir<69;receipt[dst.name]=sha(dst);continue
  im=cv2.imread(str(R/'datasets/Train2000/visible'/rec['file']));H,W=im.shape[:2];assert [H,W]==bank[n]['hw']
  low=im
  if max(W,H)>1024:
   sc=1024/max(W,H);low=cv2.resize(cv2.resize(im,(round(W*sc),round(H*sc)),interpolation=cv2.INTER_AREA),(W,H),interpolation=cv2.INTER_LINEAR)
  cache={};arms={k:[] for k in 'FTDS'};req=[]
  for u,v,c in book[n]:
   arms['F'].append(pick(bank[n]['C'],u,v,c,W,H,(0,0,W,H)));a,b,x,y=win(u,v,W,H)
   old=oldwin.get(n) or {};oldc=(old.get('windows') or {}).values();corn=[[p,q,p+round(.625*W),q+round(.625*H)] for p in (0,W-round(.625*W)) for q in (0,H-round(.625*H))]
   req.append(dict(uvc=[u,v,c],chip=[a,b,x,y],coincide_ZK=list((a,b,x,y)) in oldc,coincide_R29=list((a,b,x,y)) in corn))
   for arm,src,U,J in [('T',im,u,v),('D',low,u,v),('S',im,(u+3)%6,(v+4)%8)]:
    box=win(U,J,W,H);aa,bb,xx,yy=box;arr=np.ascontiguousarray(src[bb:yy,aa:xx]);key=(aa,bb,xx,yy,hashlib.sha256(memoryview(arr)).hexdigest())
    if key not in cache:cache[key]=detect(arr);nproc+=1
    arms[arm].append(pick(cache[key],U,J,c,W,H,box))
  save(dst,dict(name=n,wh=[W,H],requests=req,arms=arms,full_raw_COCO=bank[n]['C'],physical=len(cache)));receipt[dst.name]=sha(dst)
 save(D/f'seal-{cap}.json',{'src':sha(Path(__file__)),'raw':receipt,'prefix69':sha(D/'seal-partial-69.json'),'new_phys':nproc,'cpu_new':time.process_time()-cpu,'forward_loop_cpu':time.process_time()-ncpu,'wall':time.monotonic()-start,'peak_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 print(json.dumps({k:v for k,v in load(D/f'seal-{cap}.json').items() if k!='raw'}))
if __name__=='__main__':main()
