"""PACO same-type wheel support. No B GT, no image/detector imports."""
import os,sys,math,time,resource
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';P=V/'dot-paco-final-1222';D=V/'astra-paco-wheel-support-1222'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,load,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
t=time.monotonic();cpu=time.process_time()
def pin(p,h):assert sha(p)==h;return load(p)
def guard(ev,arg):
 if ev=='open' and isinstance(arg[0],(str,bytes,os.PathLike)):
  p=os.fsdecode(arg[0]).lower()
  if any(k in p for k in ('test1000','truth.json','/labels/','/c3r-20261214a/b.json')):raise PermissionError('no B/H/test labels')
sys.addaudithook(guard)
def ar(a):return max(0,a[2]-a[0])*max(0,a[3]-a[1])
def intr(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def c(a):return ((a[0]+a[2])/2,(a[1]+a[3])/2)
def ok(a,b,w,h):
 assert ar(a)>0 and ar(b)>0
 o=intr(a,b);ax,ay=c(a);bx,by=c(b)
 d=math.hypot((ax-bx)*w,(ay-by)*h);a0=math.hypot((a[2]-a[0])*w,(a[3]-a[1])*h);b0=math.hypot((b[2]-b[0])*w,(b[3]-b[1])*h)
 return o/(ar(a)+ar(b)-o)<=.1 and math.sqrt(max(ar(a),ar(b))/min(ar(a),ar(b)))<=2.5 and d>=.6*min(a0,b0)
scene=pin(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')['scene_groups']
stage={}
for k,h in [('A','c1a9388ca80004b8969148968abd8162e2d54d77ebd717ed1603f707b5fcc411'),('B','8fa7950b0f4632a4130769a211993fa9b7fd363a9ccfc70cb82bc23c60ccf436')]:
 s=pin(P/f'{k}-96-seal.json',h);assert s['GT_used'] is False and s['old_boxes_used'] is False and len(s['rows'])==96
 stored={};m=Counter()
 for n,hh in s['rows'].items():
  z=pin(P/k/(Path(n).stem+'.json.gz'),hh);assert z['name']==n
  w,j=z['wh'];W=[]
  for cls,sc,*b in z['kept_whole_or_part']:
   if cls=='bicycle:wheel' and ar(b)>0 and all(math.isfinite(v) for v in [sc,*b]):W.append((sc,b))
  pairs=[(r,b) for r,b in combinations(range(len(W)),2) if ok(W[r][1],W[b][1],w,j)]
  m.update(wheel_rows=len(W),raw_pair_frames=int(len(W)>1),distinct_pair_frames=int(bool(pairs)),distinct_pairs=len(pairs),wheel_frames=int(bool(W)))
  stored[n]=dict(scene=scene[Path(n).stem],wh=[w,j],wheel_rows=W,plausible_pairs=pairs)
 assert len({x['scene'] for x in stored.values()})==96
 stage[k]=m;save(D/f'{k}-blind.json.gz',stored)
save(D/'blind-support.json',{'src':sha(Path(__file__)),'counts':dict(stage),'A':sha(D/'A-blind.json.gz'),'B':sha(D/'B-blind.json.gz'),'B_GT_read':False,'prior_used':False})
# Open only A after both wheel banks sealed.
A=pin(R/'runs/research/c3r-20261214a/A.json','69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665')
ss=load(D/'blind-support.json');a=pin(D/'A-blind.json.gz',ss['A']);objects=defaultdict(list)
for z in A['annotations']:
 if not z['iscrowd'] and z['category_id']==5:objects[z['image_id']].append(z)
meters=Counter();scenes=defaultdict(set)
for im in A['images']:
 n=im['file_name'];r=a.get(n)
 if r is None:continue
 w,h=r['wh'];assert [w,h]==[im['width'],im['height']];b=[]
 for z in objects[im['id']]:
  x,y,j,k=z['bbox'];b.append([x/w,y/h,(x+j)/w,(y+k)/h])
 meters['A_bicycles']+=len(b)
 if b:scenes['bike_scenes'].add(r['scene'])
 own=[]
 for _,q in r['wheel_rows']:
  x,y=c(q);yes={i for i,g in enumerate(b) if g[0]<=x<=g[2] and g[1]<=y<=g[3] and intr(q,g)>=.8*ar(q)}
  if len(yes)>1:meters['ambiguous_wheel_owner']+=1
  own.append(yes)
 ssingle=set().union(*[z for z in own if len(z)==1],set())
 pairs={next(iter(own[i])) for i,j in r['plausible_pairs'] if len(own[i])==1 and own[i]==own[j]}
 mw=Counter(v for x in own if len(x)==1 for v in x)
 meters['one_wheel_in_unique_GT']+=len(ssingle);meters['two_rows_same_GT_before_pair_geom']+=sum(v>=2 for v in mw.values());meters['two_separate_same_GT']+=len(pairs)
 if pairs:scenes['paired_scenes'].add(r['scene'])
save(D/'aggregate.json',{'blind_counts':dict(stage),'A_counts':dict(meters),'A_scene_counts':{k:len(v) for k,v in scenes.items()},'blind_sha':sha(D/'blind-support.json'),'B_GT_read':False})
print(load(D/'aggregate.json'),sha(D/'aggregate.json'),time.process_time()-cpu,time.monotonic()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
