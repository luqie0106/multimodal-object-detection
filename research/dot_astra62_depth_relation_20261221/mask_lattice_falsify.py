"""Check the frozen depth affinity on actual Mask E5 token coordinates, no model forward/train."""
import json,os,sys,time,collections,hashlib
from pathlib import Path
import cv2 as cv
from depth_graph import graph_tensors,read_raw,OFF,STRIDE
import numpy as np
import torch
from torchvision.models.detection.transform import GeneralizedRCNNTransform
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1);cv.setNumThreads(1)
R=Path.cwd();O=Path(__file__).resolve().parent;t=time.monotonic()
sys.path.insert(0,str((R/'runs/research/astra-r7-guided-c2-paired-20261220a/source').resolve()))
import census,train_ledger
b=census.load('B');g=census.load('S')['scene_groups']
le,_=train_ledger.ledger(census,json.loads((R/'runs/data/mmd-r11-coco/train.json').read_text()))
ann=collections.defaultdict(list)
for q in b['annotations']:
 if not q['iscrowd']:ann[q['image_id']].append(q)
tr=GeneralizedRCNNTransform(800,1024,[.485,.456,.406],[.229,.224,.225]).eval()
sizes={}
def sz(x):
 k=(x['height'],x['width'])
 if k not in sizes:
   a,_=tr([torch.zeros((3,*k),dtype=torch.float32)])
   ht,wd,w,y=*a.image_sizes[0],*a.tensors.shape[-2:]
   assert w%32==0 and y%32==0
   sizes[k]=((ht,wd),(w//STRIDE,y//STRIDE))
 return sizes[k]
def T1(pos,box):
 return np.all(pos[None]>=box[:,:2],1)&np.all(pos[None]<box[:,2:],1)
data=[];miss=0;nonempty=0;mask_drift=0;edges=0
for a in b['images']:
 name=a['file_name'];stem=Path(name).stem;cl=ann[a['id']]
 raw=read_raw(R,name)
 if raw is None or raw.ndim!=2 or raw.dtype!=np.uint16:miss+=1;continue
 rgb=cv.imread(str(R/'datasets/Train2000/visible'/name),cv.IMREAD_COLOR);assert rgb is not None
 rgb=cv.cvtColor(rgb,cv.COLOR_BGR2RGB).astype('f')/255
 hw,feat=sz(a)
 graph=graph_tensors(rgb,raw,False,hw,feat)
 ww=np.asarray(graph>0)
 mask_drift+=int(np.count_nonzero(ww[0]!=ww[1])+np.count_nonzero(ww[0]!=ww[2]))
 edges+=int(ww[0].sum());nonempty+=bool(ww[0].any())
 if not len(cl):continue
 c=le[stem];hard={(c['annotations'][j]['category_id'],tuple(np.round(c['annotations'][j]['bbox'],4))) for j in c['hard_indices']}
 td=lambda x:(x['category_id'],tuple(np.round(x['bbox'],4)))
 ys=np.array([x['bbox'] for x in cl])*np.array([hw[1]/(a['width']*8),hw[0]/(a['height']*8)]*2)
 scale=80
 ys[:,2:]+=ys[:,:2]
 Fh,Fw=feat
 for q,j in enumerate(ys):
  rec=set()
  for z in (0,1):
   for side in (1,-1):
    off=(0,2*side) if z==0 else (2*side,0)
    ax=OFF.index(off);bx=OFF.index(tuple(-v for v in off))
    tri=1-z;s=j[z if side>0 else z+2]
    for a1 in (.25,.50,.75):
     xy=np.zeros(2,'i');xy[tri]=int(j[tri]+a1*(j[tri+2]-j[tri]));xy[z]=math_f=int(s)+side
     x,y=map(int,xy)
     if not (0<=x<Fw and 0<=y<Fh):continue
     prod=graph[:,[ax,bx],y,x]
     if not np.all(prod>0):continue
     q0=xy+.5
     d=np.asarray(off[::-1])
     u=T1(q0,ys);v=T1(q0+d,ys);w=T1(q0-d,ys)
     if not (u[q] and v[q] and not w[q] and u.sum()==1 and v.sum()==1 and w.sum()<=1):continue
     tag=(x,y,ax)
     if tag in rec:continue
     rec.add(tag)
     delta=(np.log(prod[:,0])-np.log(prod[:,1])).astype('float64')
     data.append((str(g[stem]),f'{stem}:{q}',cl[q]['category_id'],td(cl[q]) in hard,bool(w.sum()),*map(float,delta)))
def summarize(z):
 n=len(z)
 if not n:return None
 s=collections.defaultdict(list)
 v=np.array([x[5:] for x in z]);u=np.where(v>0,1.,np.where(v<0,0.,.5))
 for n0,x in enumerate(z):s[x[0]].append(n0)
 m=np.array([u[q].mean(0) for q in s.values()]);change=m[:,1]-m[:,2]
 rng=np.random.default_rng(46);d=change[rng.integers(len(change),size=(1800,len(change)))].mean(1)
 return dict(triples=n,gt=len({x[1] for x in z}),scenes=len(s),rgb_t_s_scene_equal=m.mean(0).tolist(),rgb_t_s_triple_mean=u.mean(0).tolist(),
    scene_real_minus_shift_ci95=np.quantile(d,[.025,.975]).tolist(),scenes_win=int(np.sum(change>0)),scenes_loss=int(np.sum(change<0)))
r=dict(description='exact frozen Mask 800/1024 aspect-preserving resize and P3 stride8 graph; RPN not run',
 masks_diff_cells=mask_drift,common_directed_edges=edges,source_no_uint16=miss,nonempty_paired_graph_images=nonempty,images=700,
 actual_image_and_lattice_shapes={str(k):v for k,v in sizes.items()},
 all=summarize(data),rgb_ambiguous=summarize([x for x in data if abs(x[5])*24<=5]),
 different_instance=summarize([x for x in data if x[4]]),subset_169_old_no_geometry=summarize([x for x in data if x[3]]),
 by_class={str(i):summarize([x for x in data if x[2]==i]) for i in range(12)},wall_s=time.monotonic()-t)
assert not torch.cuda.is_initialized()
(O/'mask-lattice-aggregate.json').write_text(json.dumps(r,indent=1));print(json.dumps({k:v for k,v in r.items() if k!='by_class'}),flush=True)
