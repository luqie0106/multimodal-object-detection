"""Independent non-interventional denominator only: no predicted point inputs, outputs cannot select views."""
from pathlib import Path
import os,sys,json
import numpy as np
from collections import defaultdict
B=Path.home()/'.local/share/mmd-q-ssd-20261221';R=Path.home()/'projects/mmd';os.chdir(R);sys.path.insert(0,str(B/'dot-pose-final-1222'));from freeze import load,save,cmod
C=cmod();b=C.load('B');sg=C.load('S')['scene_groups'];p={k:C.load(k) for k in 'FRD'};p['F']=p['F']['rows'];pc=defaultdict(list)
for a in b['annotations']:
 if not a.get('iscrowd') and a['category_id']==0:pc[a['image_id']].append(a['bbox'])
assets={};s96={r['file'] for r in load(B/'dot-pose-final-1222/roster-B.json')}
for im in b['images']:
 name=im['file_name'];key=Path(name).stem;gt=np.array(pc[im['id']],float).reshape(-1,4);gt[:,2:]+=gt[:,:2];gt/=np.array([im['width'],im['height']]*2)
 rows=np.vstack([bank[key] for bank in p.values()]);rows=rows[(rows[:,3]>0)&(rows[:,4]>0)];ov=C.iou(gt,C.xy(rows[:,1:5])).max(1) if len(gt) else np.array([])
 assets[key]={'scene':sg[key],'in96':name in s96,'ov':ov}
out={}
for tag,rows in (('B700',list(assets.values())),('B96',[v for v in assets.values() if v['in96']])):
 out[tag]={'n_images':len(rows),'n_person':sum(len(x['ov']) for x in rows),'absent_by_iou':{str(t):{'GT':sum(int((x['ov']<t).sum()) for x in rows),'scenes':len({x['scene'] for x in rows if (x['ov']<t).any()})} for t in (.5,.75,.85,.9,.95)}}
save(B/'dot-p2pnet-final-1222/support-population.json',out);print(out)
