"""Private visual montage: same contrast and sampling for each case. Only aggregate grades leave the machine."""
import os,sys,json,hashlib,collections
from pathlib import Path
import cv2 as cv,numpy as np
cv.setNumThreads(1);d=Path(__file__).resolve().parent
sys.path.insert(0,str(Path('runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source').resolve()));import census as C
rows=json.loads((d/'unexplained.private.json').read_text()); rows=sorted(rows,key=lambda x:hashlib.sha256(f"{x['scene']}:{x['k']}:{x['q']}".encode()).hexdigest())
seen=set(); rr=[]
for r in rows:
 if r['scene'] not in seen:rr.append(r);seen.add(r['scene'])
for r in rows:
 if len(rr)>=24:break
 if r not in rr:rr.append(r)
rr=rr[:24]
ann={};cat={}
for k in 'AB':
 data=C.load(k);cat.update({r['id']:r['name'] for r in data['categories']});ii={r['id']:r for r in data['images']}
 for r in data['annotations']:
  im=ii[r['image_id']];stem=Path(im['file_name']).stem;x,y,w,h=r['bbox'];ann[(stem,r['id'])]=np.array([x,y,x+w,y+h])/np.array([im['width'],im['height']]*2)
def cut(s,b):
 p=next(Path('datasets/Train2000/visible').glob(s+'.*'));im=cv.imread(str(p));H,W=im.shape[:2];x,y,X,Y=b*np.array([W,H]*2);cx,cy=(x+X)/2,(y+Y)/2; bw=max(40,2*(X-x));bh=max(40,2*(Y-y));mx,my=max(0,int(cx-bw/2)),max(0,int(cy-bh/2));nx,ny=min(W,int(cx+bw/2)),min(H,int(cy+bh/2));roi=im[my:ny,mx:nx].copy()
 sc=min(216/(nx-mx),145/(ny-my)); roi=cv.resize(roi,None,fx=sc,fy=sc);canvas=np.zeros((150,220,3),np.uint8)+38;canvas[:roi.shape[0],:roi.shape[1]]=roi
 xl,yl,Xl,Yl=map(int,((x-mx)*sc,(y-my)*sc,(X-mx)*sc,(Y-my)*sc));cv.rectangle(canvas,(xl,yl),(Xl,Yl),(80,235,80),1);return canvas
if rr:
 for i,r in enumerate(rr):
  srcs=[(p,ann[(p,j)]) for p,j in r['witness'][:2]];target=(r['k'],np.array(r['q'])/[512,288,512,288]); line=np.hstack([cut(*srcs[0]),cut(*srcs[1]),cut(*target)]); hdr=np.zeros((24,660,3),np.uint8);cv.putText(hdr,f"{i+1} {cat[r['c']]} -- sources | blind target (right)",(4,17),cv.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
  if i%6==0:page=[]
  page+= [hdr,line]
  if i%6==5 or i+1==len(rr):cv.imwrite(str(d/f'preview-{i//6}.private.jpg'),np.vstack(page))
 print(f"reviewed {len(rr)} of {len(rows)} total; {len(seen)} unique scenes in pool")
(d/'sample.private.json').write_text(json.dumps(rr))
