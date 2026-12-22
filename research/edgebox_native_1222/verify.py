"""Read without OpenCV, training weights or source images; rederive per-GT paired opportunity counts."""
import json,hashlib,gzip,sys,os
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-edges-native-1222';R=Path.home()/'projects/mmd';assert Path.cwd()==R
sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source'));import census
sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads((D/'audit.json').read_bytes());z=json.loads((D/'blind.json').read_bytes());assert sh(D/'blind.json')==a['seal_sha256']
b=census.load('B');oms={Path(x['file_name']).stem:x for x in b['images']};anns=defaultdict(list)
for v in b['annotations']:
 if not v['iscrowd']:anns[v['image_id']].append(v)
ff,rr,dd=census.load('F')['rows'],census.load('R'),census.load('D')
def overlap(g,m):
 if not len(m):return 0.
 wh=np.clip(np.minimum(g[2:],m[:,2:])-np.maximum(g[:2],m[:,:2]),0,None);inter=wh.prod(1);return float(np.max(inter/(np.prod(g[2:]-g[:2])+np.prod(m[:,2:]-m[:,:2],axis=1)-inter)))
hit=defaultdict(Counter);ng=0
for s,h in z['shards'].items():
 f=D/'B'/(s+'.json.gz');assert sh(f)==h;v=json.loads(gzip.decompress(f.read_bytes()));sz=v['size'];im=oms[s];osz=np.array([im['width'],im['height']]);out={}
 for k in ('T','S'):
  rows=np.asarray(v[k],float).reshape(-1,5);out[k]=np.c_[rows[:,:2],rows[:,:2]+rows[:,2:4]]/np.tile(sz,2);assert np.isfinite(rows).all() and all(0<=w<=1+1e-8 for w in out[k].ravel())
 assert len(out['T'])==len(out['S'])==min(*v['counts_pre_equal'],100)
 old=np.asarray(list(ff[s])+list(rr[s])+list(dd[s]),float).reshape(-1,6);og=np.c_[old[:,1:3]-old[:,3:5]/2,old[:,1:3]+old[:,3:5]/2]
 for gt in anns[im['id']]:
  ng+=1; xy=np.asarray(gt['bbox']);g=np.r_[xy[:2],xy[:2]+xy[2:]]/np.tile(osz,2)
  o,t,u=overlap(g,og),overlap(g,out['T']),overlap(g,out['S'])
  for st in a['geometry']:
   cutoff=float(st)
   for c,ok in [('all',True),('old_absent_iou50',o<.5),('old_absent_iout',o<cutoff),('small_old_absent_iout',o<cutoff and np.sqrt(xy[2:].prod())*1024/osz.max()<=32)]:
    if not ok:continue
    h=hit[(st,c)];h['eligible']+=1
    if t>=cutoff or u>=cutoff:h['both' if min(t,u)>=cutoff else 'real_only' if t>=cutoff else 'shift_only']+=1
assert ng==a['nGT']
for s,rows in a['geometry'].items():
 for k,part in rows.items():
  for n,co in part.items():assert hit[(s,k)][n]==co['n'],(s,k,n)
print(json.dumps({'reloaded_images':len(z['shards']),'GT':ng,'capacity_per_arm':a['per_arm_equal_rows'],'independent_iou_counts_verified':10*4*4,'scope':'class-free geometry only','audit_sha256':sh(D/'audit.json'),'blind_sha256':sh(D/'blind.json')}))
