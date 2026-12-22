import os,sys,cv2 as cv,numpy as np,json
from pathlib import Path
from collections import defaultdict
cv.setNumThreads(1)
sys.path.insert(0,str(Path('runs/research/astra-r7-guided-c2-paired-20261220a/source').resolve()))
import census
d=census.load('B');sc=census.load('S')['scene_groups']
import train_ledger
le,_=train_ledger.ledger(census,json.loads(Path('runs/data/mmd-r11-coco/train.json').read_bytes()))
boxes=[]
a=defaultdict(list)
for r in d['annotations']:
 if not r.get('iscrowd'):a[r['image_id']].append(r)
out=[]
for im in d['images']:
 maps=[]
 for mode in ('visible','infrared'):
  f=cv.imread('datasets/Train2000/'+mode+'/'+im['file_name'],0)
  if f is None:break
  f=cv.resize(f,(512,288),interpolation=cv.INTER_AREA).astype('f')/255
  g=[]
  for s in (.7,1.4,2.8):
   z=cv.GaussianBlur(f,(0,0),s)
   g.append([cv.Sobel(z,cv.CV_32F,1,0),cv.Sobel(z,cv.CV_32F,0,1)])
  gg=np.stack(g)
  m=np.maximum(0,np.abs(gg.sum(0))-.04)/(np.abs(gg).sum(0)+.03)
  maps.append(m); single=np.abs(gg[1])/(np.abs(gg[1])+.03)
 if len(maps)!=2:continue
 maps.append(np.roll(maps[1],256,axis=2))
 maps.extend([single,np.roll(maps[1],12,axis=2),np.roll(maps[1],12,axis=1)])
 st=Path(im['file_name']).stem; q=le[st]
 key=lambda z:(z['category_id'],*np.around(z['bbox'],4))
 hard={key(q['annotations'][i]) for i in q['hard_indices']}
 for target in a[im['id']]:
  box=target['bbox']; margins=[]
  x,y,w,h=(np.array(box)*[512/im['width'],288/im['height'],512/im['width'],288/im['height']]).round().astype(int)
  if min(w,h)<5 or min(x,y)<6 or x+w+5>=512 or y+h+5>=288:continue
  for idx,xx,yy in [(0,x,y),(0,x+w,y),(1,y,x),(1,y+h,x)]:
   ln=h if idx==0 else w; t=slice(yy+ln//4,yy+ln-ln//4)
   vals=[]
   for p in maps:
    z=p[idx].T if idx else p[idx]
    cand=np.array([z[t,xx+i-1:xx+i+2].mean() for i in (-4,0,4)])
    vals.append(float(cand[1]-max(cand[0],cand[2])))
   margins.append(vals)
   out.append((str(sc[st]),w*h<256,vals))
  boxes.append((str(sc[st]),w*h<256,key(target) in hard,np.asarray(margins)))
r=np.asarray([v[2] for v in out]); summary={}
for key,ix in [('all',np.ones(len(r),bool)),('small',np.array([x[1] for x in out]))]:
 for suffix,s in [('all',ix),('rgb_miss',ix&(r[:,0]<=0))]:
  inds=np.flatnonzero(s); scenes=defaultdict(list)
  for i in inds:scenes[out[i][0]].append((r[i]>0).tolist())
  summary[key+'_'+suffix]={'sides':len(inds),'scenes':len(scenes),'side_hit':(r[s]>0).mean(0).tolist(),'scene_equal_hit':np.mean([np.mean(y,0) for y in scenes.values()],0).tolist()}
for tag,sel in [('all',boxes),('small',[z for z in boxes if z[1]]),('hard',[z for z in boxes if z[2]])]:
 if not sel:continue
 v=np.stack([z[3] for z in sel]); full=(v>0).all(1); miss=~full[:,0]
 summary['four_'+tag]={'n':len(sel),'all_four':full.sum(0).tolist(),'all_four_given_RGB_not_all_four':full[miss].sum(0).tolist(),
  'all_four_sc': [len({sel[i][0] for i in np.flatnonzero(full[:,j]&miss)}) for j in range(full.shape[1])]}
print(json.dumps(summary));(Path(__file__).parent/'paired.json').write_text(json.dumps(summary,indent=2))
