"""Training-side denominator: spatial proximity upper bound, not interaction labels or detector evidence."""
from entry import *
os.chdir(R);C=cmod();b=C.load('B');sg=C.load('S')['scene_groups'];p={k:C.load(k) for k in 'FRD'};p['F']=p['F']['rows'];ann=defaultdict(list)
for a in b['annotations']:
 if not a.get('iscrowd'):ann[a['image_id']].append((a['category_id'],a['bbox']))
ledger=[];s96={r['file'] for r in roster()}
def close(h,o):
 gap=np.maximum(0.,np.maximum(h[:2],o[:2])-np.minimum(h[2:],o[2:]));return bool(np.linalg.norm(gap)<=.25*(h[3]-h[1]))
for im in b['images']:
 name=im['file_name'];key=Path(name).stem;labels=ann[im['id']];bb=np.array([v[1] for v in labels],float).reshape(-1,4);bb[:,2:]+=bb[:,:2];cl=np.array([v[0] for v in labels]);wh=np.array([im['width'],im['height']]*2)
 rows=np.vstack([z[key] for z in p.values()]);rows=rows[(rows[:,3]>0)&(rows[:,4]>0)];ov=C.iou(bb/wh,C.xy(rows[:,1:5])).max(1)
 for i,cat in enumerate(cl):
  if cat not in set(MAP.values()):continue
  near=any(close(bb[i],bb[j]) for j in range(len(cl)) if j!=i and cl[j] in set(MAP.values())-{0}) if cat==0 else any(close(bb[j],bb[i]) for j in range(len(cl)) if cl[j]==0)
  ledger.append((sg[key],name in s96,int(cat),near,float(ov[i])))
out={}
for tag,rs in [('B700',ledger),('B96',[v for v in ledger if v[1]])]:
 out[tag]={}
 for role,rows in [('subject',[v for v in rs if v[2]==0]),('object',[v for v in rs if v[2]!=0])]:
  out[tag][role]={}
  for t in (.5,.75,.85,.9,.95):
   m=[v for v in rows if v[4]<t];near=[v for v in m if v[3]];out[tag][role][str(t)]={'allGT':len(rows),'old_geom_absent':len(m),'absent_nearby_partner':len(near),'near_scenes':len({v[0] for v in near}),'near_cls':dict(Counter(str(v[2]) for v in near))}
save(D/'support.json',out);print(out['B96']['object']['0.5'],out['B700']['object']['0.5'])
