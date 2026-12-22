"""A-only part-envelope calibration, fixed B seats. No full-object inputs to part inference."""
from native import *
from collections import defaultdict
from itertools import combinations
import numpy as np,math
P=D.parent/'dot-pose-final-1222'
def cc():
 sys.path.insert(0,str(ROOT/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'));import census;return census
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersect(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b):
 i=intersect(a,b);return i/max(1e-12,area(a)+area(b)-i)
def ctr(b):return (b[0]+b[2])/2,(b[1]+b[3])/2
def geometry(a,b):
 env=np.asarray([min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]);dx,dy=np.subtract(ctr(a),ctr(b))
 dist=math.sqrt(dx*dx+dy*dy)/max(1e-7,(area(a)*area(b))**.25);return env,dist
def read(tag):
 r=load(D/f'{tag}-96-seal.json');raw={}
 for a in load(P/('roster-'+tag+'.json')):
  n=a['file'];p=D/tag/(Path(n).stem+'.json.gz');assert sha(p)==r['rows'][n];raw[n]=(a['scene'],load(p))
 return raw
def fit():
 rows=cc().load('A');by={r['file_name']:r for r in rows['images']};aa=defaultdict(list)
 for a in rows['annotations']:
  if not a['iscrowd']:aa[a['image_id']].append(a)
 tab=defaultdict(list);npairs=0
 for name,(sc,z) in read('A').items():
  im=by[name];w,h=z['wh'];gt=[];objects={}
  for r in aa[im['id']]:
   x,y,ww,hh=r['bbox'];gt.append((r['category_id'],[x/w,y/h,(x+ww)/w,(y+hh)/h]))
  for part,score,*bb in z['kept_whole_or_part']:
   if ':' not in part or area(bb)<=0:continue
   par=part.split(':')[0];x,y=ctr(bb);ct=[(area(g),j) for j,(c,g) in enumerate(gt) if c==MAP[par] and g[0]<=x<=g[2] and g[1]<=y<=g[3] and intersect(bb,g)>=.8*area(bb)]
   if ct:
    _,j=min(ct);parts=objects.setdefault(j,{});prev=parts.get(part)
    if prev is None or score>prev[0]:parts[part]=(score,bb)
  for j,parts in objects.items():
   for a,b in combinations(sorted(parts),2):
    e,d=geometry(parts[a][1],parts[b][1]);wh=e[2:]-e[:2]
    if min(wh)<1e-6 or d<=0:continue
    off=(np.array(gt[j][1])-e)/np.tile(wh,2);tab[(a,b)].append((sc,d,off));npairs+=1
 out={}
 for (a,b),q in tab.items():
  sc=len({x[0] for x in q})
  if sc>=5:out[a+'|'+b]={'scenes':sc,'n':len(q),'log_distance':float(np.median([math.log(x[1]) for x in q])),'m':np.median([x[2] for x in q],axis=0).tolist()}
 save(D/'fit.json',{'code':sha(Path(__file__)),'pair_types':out,'raw_train_pairs':npairs,'eligible_count':len(out),'scene_cut':5,'Aseal':sha(D/'A-96-seal.json')});return out
def cast(e,m):
 wh=e[2:]-e[:2];b=e+np.tile(wh,2)*np.array(m);center=(b[:2]+b[2:])/2;half=(b[2:]-b[:2])/2;ec=(e[:2]+e[2:])/2;sc=2*ec-center
 return np.clip(b,0,1).tolist(),np.clip(np.r_[sc-half,sc+half],0,1).tolist()
def predict(fit):
 out={};stats=defaultdict(int)
 for name,(scene,r) in read('B').items():
  pa=defaultdict(list);whole=[]
  for typ,v,*bb in r['kept_whole_or_part']:
   if ':' not in typ:whole.append([MAP[typ],v,*bb])
   elif area(bb)>0:pa[typ].append((v,bb))
  pool=[]
  for k,q in fit.items():
   a,b=k.split('|')
   for p,x in pa.get(a,[]):
    for s,y in pa.get(b,[]):
     e,di=geometry(x,y)
     if di<1e-6:continue
     cost=abs(math.log(di)-q['log_distance']);conf=math.sqrt(p*s)*math.exp(-cost)
     pool.append((conf,a,b,tuple(e),q['m']))
  # Independent of T/S direction: freeze seats with the observed pair envelope only.
  ts=[];ss=[];os_=[]
  for conf,a,b,et,m in sorted(pool,key=lambda v:(-v[0],v[1],v[2],v[3])):
   c=MAP[a.split(':')[0]]
   if any(row[0]==c and iou(et,row[2:])>=.7 for row in os_):continue
   e=np.asarray(et);t,s=cast(e,m)
   if min(area(t),area(s))<=0:continue
   ts.append([c,conf,*t]);ss.append([c,conf,*s]);os_.append([c,conf,*et])
   if len(ts)==100:break
  f=sorted(whole,key=lambda v:(-v[1],v[0],*v[2:]))[:100]
  out[name]={'T':ts,'S':ss,'O':os_,'F':f,'F_q':f[:min(len(f),len(ts))],'T_q':ts[:min(len(f),len(ts))]};stats['possible_pairs']+=len(pool);stats['seats']+=len(ts)
 save(D/'blind-B.json.gz',out);save(D/'class-seal.json',{'fit':sha(D/'fit.json'),'Bseal':sha(D/'B-96-seal.json'),'native_sha':sha(D/'blind-B.json.gz'),'stats':dict(stats),'B_labels_read':False})
if __name__=='__main__':predict(fit())
