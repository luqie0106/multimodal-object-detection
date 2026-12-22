import hashlib,os,sys,math,time,statistics as stat
from collections import defaultdict,Counter
from pathlib import Path
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';P=V/'dot-paco-final-1222';D=V/'astra-paco-wheel-support-1222'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,load,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
def pin(p,h):assert sha(p)==h;return load(p)
def ar(a):return max(0,a[2]-a[0])*max(0,a[3]-a[1])
def intr(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def c(a):return ((a[0]+a[2])/2,(a[1]+a[3])/2)
def guard(ev,arg):
 if ev=='open' and isinstance(arg[0],(str,bytes,os.PathLike)):
  p=os.fsdecode(arg[0]).lower()
  if any(k in p for k in ('test1000','truth.json','/labels/','/c3r-20261214a/b.json')):raise PermissionError('no B/H/test labels')
sys.addaudithook(guard)
sys.path.insert(0,str(R));import e05_competition_eval as E
start=time.monotonic();cpu=time.process_time()
assert not(D/'pair-seal.json').exists()
ss=pin(D/'blind-support.json','b2d5fb537fae251c8ffd78912818c1f6f6ea36eaff0aa136b523fea4e9059b33');a,b=[pin(D/(k+'-blind.json.gz'),ss[k]) for k in 'AB']
assert not {z['scene'] for z in a.values()}&{z['scene'] for z in b.values()}
A=pin(R/'runs/research/c3r-20261214a/A.json','69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665')
anno=defaultdict(list)
for g in A['annotations']:
 if not g['iscrowd'] and g['category_id']==5:anno[g['image_id']].append(g)
def env(a,b):return [min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
def logd(a,b,w,h):
 ax,ay=c(a);bx,by=c(b)
 diag=(math.hypot((a[2]-a[0])*w,(a[3]-a[1])*h)+math.hypot((b[2]-b[0])*w,(b[3]-b[1])*h))/2
 return math.log(math.hypot((ax-bx)*w,(ay-by)*h)/diag)
def iou(a,b):
 z=intr(a,b);return z/(ar(a)+ar(b)-z)
fits=defaultdict(list)
for im in A['images']:
 n=im['file_name']
 if n not in a:continue
 q=a[n];w,h=q['wh'];wheel=q['wheel_rows']
 db=[]
 for r in anno[im['id']]:
  x,y,X,Y=r['bbox'];db.append([x/w,y/h,(x+X)/w,(y+Y)/h])
 own=[]
 for _,p in wheel:
  x,y=c(p);own.append({j for j,box in enumerate(db) if box[0]<=x<=box[2] and box[1]<=y<=box[3] and intr(p,box)>=.8*ar(p)})
 for j,g in enumerate(db):
  pairs=[]
  for e,f in q['plausible_pairs']:
   if own[e]!={j} or own[f]!={j}:continue
   s,x=wheel[e];t,y=wheel[f];en=env(x,y);pairs.append((iou(g,en),s*t,-e,-f,en,logd(x,y,w,h)))
  if not pairs:continue
  _,_,_,_,o,d=max(pairs);width=o[2]-o[0];height=o[3]-o[1];fits[q['scene']].append(((g[0]-o[0])/width,(g[1]-o[1])/height,(g[2]-o[2])/width,(g[3]-o[3])/height,d))
assert len(fits)==5 and sum(map(len,fits.values()))==7
u=[list(map(stat.median,zip(*j))) for j in fits.values()];policy=list(map(stat.median,zip(*u)))
save(D/'fit-A.json',{'policy':policy,'scenes':len(fits),'same_instance_pairs':sum(map(len,fits.values())),'frozen_support':sha(D/'blind-support.json'),'src':sha(Path(__file__))})
def ex(o):
 w,h=o[2]-o[0],o[3]-o[1];a,b,c,d,_=policy
 return [o[0]+a*w,o[1]+b*h,o[2]+c*w,o[3]+d*h]
def rotated(a,b,w,h):
 ax,ay=c(a);bx,by=c(b);mx=(ax+bx)/2;my=(ay+by)/2;dx=(bx-ax)/2*w;dy=(by-ay)/2*h
 xa,ya=mx+dy/w,my-dx/h;xb,yb=mx-dy/w,my+dx/h
 return env([a[0]+xa-ax,a[1]+ya-ay,a[2]+xa-ax,a[3]+ya-ay],[b[0]+xb-bx,b[1]+yb-by,b[2]+xb-bx,b[3]+yb-by])
def coord(p,sc):
 l,t,r,b=[min(1.,max(0.,u)) for u in p]
 z=E.Box(5,((l+r)/2,(t+b)/2,r-l,b-t),sc)
 return [5,*z.xywh,sc] if E.valid_box(z) else None
old=pin(P/'B-96-seal.json','8fa7950b0f4632a4130769a211993fa9b7fd363a9ccfc70cb82bc23c60ccf436')
bank={};counts=Counter()
for n,q in b.items():
 w,h=q['wh'];k=q['wheel_rows'];ds=[]
 for i,j in q['plausible_pairs']:
  a1,U=k[i];a2,V=k[j];sc=math.sqrt(a1*a2)*math.exp(-abs(logd(U,V,w,h)-policy[-1]))
  ds.append((sc,-i,-j,U,V))
 three={x:[] for x in 'OTS'}
 for p,_,_,a1,a2 in sorted(ds,reverse=True)[:4]:
  o=env(a1,a2);codes=[coord(z,p) for z in (o,ex(o),ex(rotated(a1,a2,w,h)))]
  if any(z is None for z in codes):counts['degenerate_all']+=1;continue
  for arm,z in zip('OTS',codes):three[arm].append(z)
 x=pin(P/'B'/(Path(n).stem+'.json.gz'),old['rows'][n])
 F=[]
 for typ,sc,l,t,rgt,bt in x['kept_whole_or_part']:
  if typ!='bicycle':continue
  q=E.Box(5,((l+rgt)/2,(t+bt)/2,rgt-l,bt-t),sc)
  if E.valid_box(q):F.append([5,*q.xywh,sc])
 F=sorted((z for z in F if z),key=lambda z:-z[-1]);three.update({'F':F,'Q':F[:4]});counts['matched_seats']+=len(three['T'])
 bank[n]=three
save(D/'paired-B.json.gz',bank)
save(D/'pair-seal.json',{'paired_sha':sha(D/'paired-B.json.gz'),'fit_sha':sha(D/'fit-A.json'),'code':sha(Path(__file__)),'counts':dict(counts),'n_B':len(bank),'B_GT_read':False,'cpu_s':time.process_time()-cpu,'wall_s':time.monotonic()-start})
print(load(D/'pair-seal.json'),flush=True)
