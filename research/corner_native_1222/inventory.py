"""Audit all 1,400 train images: counterfactual pairs are disjoint, same-class, distinct endpoints, ordered in both directions."""
import math,json,collections,hashlib
from pathlib import Path as P
R=P.home()/'projects/mmd';D=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/corner'; CTR=R/'runs/research/astra-r9-corner-squeeze-h600-64-20261221a'; data=R/'runs/data/mmd-r11-coco/train.json'
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def transform(w,h):
 f=min(511/max(h,w),1.);nh,nw=max(1,round(h*f)),max(1,round(w*f));ph,pw=nh|127,nw|127
 cy,cx=nh//2,nw//2;sy,sx=max(0,cy-ph//2),max(0,cx-pw//2);top,left=ph//2-(cy-sy),pw//2-(cx-sx)
 return ph,pw,nh,nw,top,left,h,w
def endpoints(bb,m):
 ph,pw,nh,nw,top,left,h,w=m;oh,ow=(ph+1)//8,(pw+1)//8
 x,y,bw,bh=bb
 x0=(x*nw/w+left)*ow/pw;x1=((x+bw)*nw/w+left)*ow/pw;y0=(y*nh/h+top)*oh/ph;y1=((y+bh)*nh/h+top)*oh/ph
 return tuple(max(0.,min(v,n-1.00001)) for v,n in zip((x0,y0,x1,y1),(ow,oh,ow,oh)))
def unambiguous(rows):
 cells=lambda b: tuple(map(int,b))
 tc=collections.Counter(cells(v[1])[:2] for v in rows);bc=collections.Counter(cells(v[1])[2:] for v in rows)
 return [v for v in rows if tc[cells(v[1])[:2]]==1 and bc[cells(v[1])[2:]]==1]
def matching(rows):
 # Strictly positive crossed boxes after discretization, different TL/BR cells, actual same class.
 pairs=[];existing=set(); multi=set();admiss=set()
 for i,(cl,a,*_) in enumerate(rows):
  for j,(cl2,b,*_) in enumerate(rows[:i]):
   if cl!=cl2:continue
   multi.update((i,j));ax,ay,az,aw=map(int,a);bx,by,bz,bw=map(int,b)
   if (ax,ay)==(bx,by) or (az,aw)==(bz,bw):continue
   if not (bz>ax and bw>ay and az>bx and aw>by):continue
   admiss.update((i,j))
   if i not in existing and j not in existing:
    existing.update((i,j));pairs.append((j,i))
 return pairs,multi,admiss
if __name__=='__main__':
 d=json.loads(data.read_bytes()); cat=[c['name'] for c in d['categories']];by=collections.defaultdict(list);counts=collections.Counter();positive=collections.Counter(); eligimages=0; multis=0; adm=0;ga=0;scene=lambda fn: P(fn).stem.rsplit('_',1)[0] if '_' in fn else P(fn).stem
 for a in d['annotations']:by[a['image_id']].append(a)
 scenes=set()
 for z in d['images']:
  m=transform(z['width'],z['height']);rows=[(a['category_id'],endpoints(a['bbox'],m)) for a in sorted(by[z['id']],key=lambda v:v['id']) if not a['iscrowd']];counts.update(cat[v[0]] for v in rows);rows=unambiguous(rows);ps,mm,aa=matching(rows);multis+=len(mm);adm+=len(aa);ga+=len(ps)
  if ps:eligimages+=1;scenes.add(scene(z['file_name']))
  for i,j in ps:positive[cat[rows[i][0]]]+=2
 hist=json.loads((CTR/'score.json').read_bytes());out={}
 for pool in ('P2E2','P13E2'):
  rr=[v for k,v in hist['gt_geometry'].items() if k.startswith(pool+'/')]
  out[pool]={f'{x:.2f}':sum(v.get(f'{x:.2f}_pool_geometry_absent_and_probe_correct',0) for v in rr) for x in [.5,.75,.85,.9,.95]}
 result=dict(total=sum(counts.values()),images=len(d['images']),distinct_sameclass_objects=multis,eligible_crosspair_objects_before_disjoint=adm,disjoint_pairs=ga,disjoint_targets=2*ga,images_with_intervention=eligimages,class_total=counts,class_disjoint_targets=positive,old_H64_correct_native_with_absent_pool_geom=out,old_H64_receipt_sha=sh(CTR/'score.json'),Train1400=sh(data),warning='No current learned performance or formal AP measured here. Scene count omitted; filename prefixes are not the canonical scene partition.')
 print(json.dumps(result,indent=1))
