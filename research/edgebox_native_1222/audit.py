import os,json,gzip,hashlib,sys
from pathlib import Path
from collections import Counter
import numpy as np
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-edges-native-1222';R=Path.home()/'projects/mmd';assert Path.cwd()==R
sys.path[:0]=[str(R),str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census,e05_competition_eval as E
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
zs=json.loads((D/'blind.json').read_bytes());assert not zs['labels_seen'] and len(zs['shards'])==96
by={}
for s,h in zs['shards'].items():
 p=D/'B'/(s+'.json.gz');assert sha(p)==h;z=json.loads(gzip.decompress(p.read_bytes()));assert z['stem']==s and len(z['T'])==len(z['S'])==min(*z['counts_pre_equal'],100);by[s]=z
B=census.load('B');gr=census.load('S')['scene_groups'];ims={int(i['id']):i for i in B['images']};old={k:census.load(k) for k in 'FRD'};old['F']=old['F']['rows']
stats=[];hnum=0
for s,z in by.items():
 im=next(v for v in ims.values() if Path(v['file_name']).stem==s);w,h=im['width'],im['height'];a=[a for a in B['annotations'] if a['image_id']==im['id'] and not a['iscrowd']];cats=[a['category_id'] for a in a];gt=np.array([a['bbox'] for a in a],float).reshape(-1,4);gt[:,2:]+=gt[:,:2];gt/=np.array([w,h,w,h]);small=np.sqrt((gt[:,2]-gt[:,0])*w*(gt[:,3]-gt[:,1])*h)*1024/max(w,h)<=32
 old_best=np.zeros(len(a))
 for p in old.values():
  arr=np.asarray(p[s],dtype=float).reshape(-1,6);ious=census.iou(gt,census.xy(arr[:,1:5]));old_best=np.maximum(ious.max(1,initial=0),old_best)
 m={};hnum+=len(z['T'])
 for k in ('T','S'):
  b=np.array(z[k],float).reshape(-1,5)[:,:4].copy();b[:,2:]+=b[:,:2];b/=np.tile(z['size'],2);m[k]=census.iou(gt,b).max(1,initial=0)
 for j,a0 in enumerate(a):
  stats.append((str(gr[s]),int(a0['category_id']),bool(small[j]),float(old_best[j]),float(m['T'][j]),float(m['S'][j])))
def count(q):return dict(n=len(q),scenes=len(set(x[0] for x in q)),classes=dict(Counter(E.CLASSES[x[1]] for x in q)))
summary={}
for t in E.IOU_THRESHOLDS:
 view={}
 for key,ls in [('all',stats),('old_absent_iou50',[x for x in stats if x[3]<.5]),('old_absent_iout',[x for x in stats if x[3]<t]),('small_old_absent_iout',[x for x in stats if x[3]<t and x[2]])]:
  view[key]={'eligible':count(ls),'real_only':count([x for x in ls if x[4]>=t and x[5]<t]),'shift_only':count([x for x in ls if x[5]>=t and x[4]<t]),'both':count([x for x in ls if min(x[4:])>=t])}
 summary[str(t)]=view
out={'scope':'class-free geometry, not a TP receipt or mAP','nGT':len(stats),'scenes':len(set(gr[s] for s in by)),'per_arm_equal_rows':hnum,'seal_sha256':sha(D/'blind.json'),'geometry':summary}
with (D/'audit.json').open('x') as f:json.dump(out,f,indent=2)
print('done',out['nGT'],hnum)
