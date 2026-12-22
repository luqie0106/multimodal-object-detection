from ioex import *
from collections import defaultdict,Counter
import time,io
c=cc();A=c.load('A');B=c.load('B')['images'];groups=c.load('S')['scene_groups'];sc=defaultdict(list)
for im in A['images']:sc[str(groups[Path(im['file_name']).stem])].append(im)
assert not set(sc)&{str(groups[Path(im['file_name']).stem]) for im in B}
# Separate all B label access from proposal generator.
put(D/'blind-images.json',[dict(file=im['file_name'],scene=str(groups[Path(im['file_name']).stem])) for im in B])
gt=defaultdict(list)
for q in A['annotations']:
 if not q['iscrowd']:gt[q['image_id']].append(q)
tic=time.monotonic();d=[];p=[];own=[];meta=[];cnt=Counter()
for j,(scene,g) in enumerate(sorted(sc.items())):
 im=min(g,key=lambda x:h('A',x['file_name']));name=im['file_name']; l,ds,(H,W),(w,hg)=features(name);assert (w,hg)==(im['width'],im['height'])
 v=gt[im['id']];cnt['train_GT']+=len(v)
 if not v or not len(l):continue
 boxes=np.array([x['bbox'] for x in v],float);boxes[:,:2]*=[W/w,H/hg];boxes[:,2:]*=[W/w,H/hg];xy=boxes[:,:2];wh=boxes[:,2:]
 contains=np.all(l[:,None,:2]>=xy[None],axis=2)&np.all(l[:,None,:2]<=xy[None]+wh[None],axis=2)
 inner=np.all(l[:,None,:2]-l[:,None,2:3]*.5>=xy[None],axis=2)&np.all(l[:,None,:2]+l[:,None,2:3]*.5<=xy[None]+wh[None],axis=2)
 for k,an in enumerate(v):
  ids=np.flatnonzero(inner[:,k]&(contains.sum(1)==1))[:24]
  if len(ids)<3:continue
  tid=len(meta); vals=l[ids].copy();vals[:,:2]-=(xy[k]+wh[k]/2);d.append(ds[ids]);p.append(vals);own.extend([tid]*len(ids));meta.append([an['id'],an['category_id'],*wh[k]])
 if j%50==0:print(j,len(meta),round(time.monotonic()-tic,1),flush=True)
f=D/'templates.npz';buf=io.BytesIO();np.savez_compressed(buf,d=np.concatenate(d),points=np.concatenate(p),owner=np.array(own,np.int32),meta=np.array(meta));put(f,buf.getvalue())
with np.load(f) as rr:assert rr['d'].shape==(len(own),128) and len(rr['meta'])==len(meta)
put(D/'fit.json',dict(input_sha={k:c.P[k][1] for k in 'ABS'},scenes=len(sc),GT=cnt['train_GT'],templates=len(meta),features=len(own),archive_sha=dig(f),per_class=dict(Counter(int(x[1]) for x in meta)),sec=time.monotonic()-tic,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
