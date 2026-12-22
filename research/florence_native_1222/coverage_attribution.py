"""Postseal diagnosis: generic decoder geometry is not a legal detection; separate from actual matched TP."""
from blind import *
import numpy as np
from collections import Counter,defaultdict
sys.path[:0]=[str(ROOT),str(ROOT/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census
K=int(sys.argv[1]);s=read(D/f'before-labels-{K}.json');assert s['B']==K and hashf(D/f'before-labels-{K}.json')==read(D/f'readback-{K}.json')['blind_sha']
BB=census.load('B');SG=census.load('S')['scene_groups'];OO={t:census.load(t) for t in 'FRD'};OO['F']=OO['F']['rows']
ims={int(im['id']):im for im in BB['images']};ann=defaultdict(list)
for a in BB['annotations']:
 if not a.get('iscrowd'):ann[a['image_id']].append(a)
cur=[];old=[];gts=[];scenes=[];labels=Counter();mapped=Counter();non=Counter()
for zz,h in s['B_shards'].items():
 im=ims[int(zz)];frame=Path(im['file_name']).stem;w,hh=im['width'],im['height'];p=D/'progress'/(zz+'.json.gz');assert hashf(p)==h;z=read(p);bb=z['decoded']['bboxes'];ls=z['decoded']['labels'];assert len(bb)==len(ls);labs=[]
 for k in ls:
  k=' '.join(k.lower().strip().split());c=MAP.get(k,-1);labs.append(c);labels[k]+=1
  if c>=0:mapped[k]+=1
  else:non[k]+=1
 gt=ann[int(zz)];gc=np.asarray([int(a['category_id']) for a in gt]);gg=np.asarray([a['bbox'] for a in gt],dtype=float).reshape(-1,4);gg[:,2:]+=gg[:,:2];gg/=np.array([w,hh,w,hh])
 mat=census.iou(gg,np.asarray(bb,float).reshape(-1,4)/np.array([w,hh,w,hh]));ll=np.asarray(labs)
 def mx(v):return v.max(1,initial=0.)
 any0=np.zeros(len(gg));same0=any0.copy()
 for q in OO.values():
  v=np.asarray(q[frame],float).reshape(-1,6);mm=census.iou(gg,census.xy(v[:,1:5]));any0=np.maximum(any0,mx(mm));same0=np.maximum(same0,mx(mm*(v[:,0]==gc[:,None])*(v[:,5]>=.001)))
 old.extend(zip(any0,same0));cur.extend(zip(mx(mat),mx(mat*(ll>=0)),mx(mat*(ll==gc[:,None])),mx(mat*(ll<0))));gts.extend(gc.tolist());scenes.extend([str(SG[frame])]*len(gc))
old=np.array(old);cur=np.array(cur);g=np.array(gts);sg=np.array(scenes)
def count(b):return {'gt':int(b.sum()),'scenes':len(set(sg[b].tolist())),'class_index_counts':np.bincount(g[b],minlength=12).tolist()}
data={}
for t in (.5,.55,.6,.65,.7,.75,.8,.85,.9,.95):
 cohort={'old_any_missing_same_iou':old[:,0]<t,'strict_no_old_box_at50':old[:,0]<.50,'old_wrong_or_unclassified_at_iou':(old[:,0]>=t)&(old[:,1]<t)}
 data[str(t)]={q:{'eligible':count(b),'any_native_geometry':count(b&(cur[:,0]>=t)),'mapped_any_category_geometry':count(b&(cur[:,1]>=t)),'right_category_geometry':count(b&(cur[:,2]>=t)),'only_unmapped_noun_has_geometry':count(b&(cur[:,3]>=t)&(cur[:,1]<t))} for q,b in cohort.items()}
emit(D/f'coverage-{K}.json',{'scope':'Raw per-GT overlap only, not one-to-one, TP, fusion, class transfer or realizable AP. No word mapping changes.','groundtruth':len(g),'B':K,'stats':data,'raw_noun_counts':labels,'mapped_noun_counts':mapped,'unmapped_noun_counts':non,'sha256_blind':hashf(D/f'before-labels-{K}.json')})
