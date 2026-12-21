import os,sys,json,hashlib,time,resource,collections,itertools
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import cv2 as c,numpy as n
c.setNumThreads(1); c.setRNGSeed(46)
P=Path(__file__).resolve().parent; root=Path.cwd(); W,H=512,288
sys.path.insert(0,str((root/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source').resolve()))
import census as C
def dump(name,v):
 p=P/name;p.write_text(json.dumps(v,sort_keys=True,allow_nan=False,indent=2));return hashlib.sha256(p.read_bytes()).hexdigest()
def ncc(x,y):
 x=x.astype(float).ravel();y=y.astype(float).ravel(); x-=x.mean();y-=y.mean()
 return 0. if min(x.std(),y.std())<8 else float(n.dot(x,y)/n.sqrt(n.dot(x,x)*n.dot(y,y)))
def ov(a,b):
 a=n.asarray(a);b=n.asarray(b);d=n.maximum(0,n.minimum(a[2:],b[2:])-n.maximum(a[:2],b[:2])).prod()
 return float(d/max(1e-12,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-d))
def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True).encode()).hexdigest()
def gen():
 z={f:C.load(f) for f in 'AB'}; groups=C.load('S')['scene_groups']
 times=time.monotonic();result={}; ledger={}; roi_data={}; overall={}
 for split,db in z.items():
  orb=c.ORB_create(nfeatures=500,edgeThreshold=15,fastThreshold=10); bf=c.BFMatcher(c.NORM_HAMMING)
  thumbs={};kp={};ims={};g=collections.defaultdict(list);idx={};source=collections.defaultdict(list); stats=collections.Counter()
  for r in db['images']:
   k=Path(r['file_name']).stem;idx[r['id']]=(k,r);p=root/'datasets/Train2000/visible'/r['file_name'];assert p.is_file(),p
   im=c.resize(c.imread(str(p),c.IMREAD_REDUCED_GRAYSCALE_2),(W,H),interpolation=c.INTER_AREA)
   ims[k]=im;thumbs[k]=c.resize(im,(16,12),interpolation=c.INTER_AREA).astype(float);g[groups[k]].append(k)
   pts,ds=orb.detectAndCompute(im,None);kp[k]=n.array([x.pt for x in pts],n.float32),ds
  for ann in db['annotations']:
   if ann.get('iscrowd'):continue
   k,r=idx[ann['image_id']];x,y,w,h=ann['bbox'];box=n.array([x,y,x+w,y+h])*[W/r['width'],H/r['height']]*2 if False else n.array([x,y,x+w,y+h])*n.array([W/r['width'],H/r['height']]*2)
   source[k].append((ann['category_id'],box,ann['id']))
  for group,ks in sorted(g.items()):
   for target in sorted(ks):
    voters=[]
    neighbors=sorted((k for k in ks if k!=target and n.abs(thumbs[k]-thumbs[target]).mean()>=2.),key=lambda k:(n.square(thumbs[k]-thumbs[target]).mean(),k))[:4];stats['directed_pairs']+=len(neighbors)
    for k in neighbors:
     a,da=kp[k];b,dbb=kp[target]
     if da is None or dbb is None or min(len(da),len(dbb))<20: continue
     def gm(d,e):return {(m.queryIdx,m.trainIdx) for m,s in bf.knnMatch(d,e,k=2) if m.distance<.75*s.distance}
     pairs=sorted(gm(da,dbb)&{(j,i) for i,j in gm(dbb,da)})
     if len(pairs)<20:continue
     aa=a[[i for i,j in pairs]];bb=b[[j for i,j in pairs]];R,mask=c.estimateAffinePartial2D(aa,bb,method=c.RANSAC,ransacReprojThreshold=2.5,maxIters=800,confidence=.99)
     if R is None:continue
     ok=mask.ravel().astype(bool)
     if ok.sum()<16 or ok.mean()<.5 or not .55<=n.sqrt(n.linalg.det(R[:,:2]))<=1.8 or min(c.contourArea(c.convexHull(arr[ok]))/(W*H) for arr in (aa,bb))<.08:continue
     stats['registered']+=1
     warped=c.warpAffine(ims[k],R,(W,H),flags=c.INTER_LINEAR)
     for cl,box,j in source[k]:
      x,y,X,Y=box
      corners=n.array([[x,y],[X,y],[x,Y],[X,Y]])@R[:,:2].T+R[:,2]; q=n.r_[corners.min(0),corners.max(0)]
      if (q[:2]<0).any() or (q[2:]>[W,H]).any() or n.min(q[2:]-q[:2])<6:continue
      u,v,U,V=n.round(q).astype(int)
      score=ncc(c.resize(warped[v:V,u:U],(16,16)),c.resize(ims[target][v:V,u:U],(16,16)))
      if score>=.65:voters.append(dict(c=int(cl),q=q.tolist(),s=k,j=int(j),r=score))
    candidates=[]
    for i,v in enumerate(voters):
     same={}
     for w in voters:
      if w['s']==v['s'] or w['c']!=v['c'] or ov(w['q'],v['q'])<.65: continue
      if w['s'] not in same or w['r']>same[w['s']]['r']:same[w['s']]=w
     if not same:continue
     vs=list(same.values())+[v];q=n.median([w['q'] for w in vs],0).tolist()
     candidates.append(dict(c=v['c'],q=q,n=len(vs),r=min(w['r'] for w in vs),source=[[w['s'],w['j']] for w in vs]))
    chosen=[]
    for v in sorted(candidates,key=lambda v:(-v['n'],-v['r'],v['c'],v['q'])):
     if any(w['c']==v['c'] and ov(w['q'],v['q'])>=.5 for w in chosen):continue
     chosen.append(v)
    result[target]=chosen;stats['voters']+=len(voters);stats['chosen']+=len(chosen)
  overall[split]=dict(stats)
 sha=dump('peer_proposals.private.json',result);return sha,overall
def score():
 stamps=time.monotonic();sha,overall=gen()
 bank=json.loads((P/'peer_proposals.private.json').read_text());sg=C.load('S')['scene_groups'];summary={};consider=[]
 old={k:C.load(k) for k in 'FRD'};old['F']=old['F']['rows']
 for fold in 'AB':
  db=C.load(fold);gt=collections.defaultdict(list);images={r['id']:r for r in db['images']}; neg=[]
  for ann in db['annotations']:
   if ann.get('iscrowd'):continue
   r=images[ann['image_id']]; k=Path(r['file_name']).stem;x,y,w,h=ann['bbox'];q=(n.array([x,y,x+w,y+h])*n.array([W/r['width'],H/r['height']]*2)).tolist();gt[k].append((ann['category_id'],q,int(ann['id'])))
  for arm in ['real','mirror']:
   hist=collections.Counter(); names=collections.defaultdict(set);good=collections.defaultdict(set); totals=collections.Counter();by=collections.Counter()
   for r in db['images']:
    k=Path(r['file_name']).stem;seen=collections.defaultdict(set)
    for p in bank[k]:
     cl=p['c'];q=list(p['q'])
     if arm=='mirror':q=[W-q[2],q[1],W-q[0],q[3]]
     vv=[ov(q,v) for c,v,j in gt[k]];aa=max(vv,default=0.); vv0=[(z,j) for (c,v,j),z in zip(gt[k],vv) if c==cl]; m,j=max(vv0,default=(0.,-1));hist['rows']+=1
     for v in (.5,.75,.85,.9,.95):
      if m>=v:hist[str(v)]+=1;names[str(v)].add(sg[k]);good[str(v)].add(j)
     if aa<.1:
      hist['unexplained']+=1;names['unexplained'].add(sg[k]);by[str(cl)]+=1
      if arm=='real':
       checked={}
       if fold=='B':
        for zz,ss in old.items():
         aa0=n.array(ss[k],dtype=float);f=aa0[(aa0[:,0]==cl)&(aa0[:,5]>=.10)]
         checked[zz]=float(max((ov(q,v) for v in C.xy(f[:,1:5])*[W,H,W,H]),default=0.))
       neg.append(dict(k=k,scene=sg[k],q=q,c=cl,witness=p['source'],rho=p['r'],existing=checked)); 
   summary[fold+'-'+arm]=dict(hist=hist,scene={a:len(b) for a,b in names.items()},distinct_gt={a:len(b) for a,b in good.items()},unexplained_by_class=by)
  consider+=neg
 dump('unexplained.private.json',consider)
 dump('summary.json',dict(protocol='No destination label in that destination candidate generator; peer annotations train only; masked-target-label transfer precision/recall not standalone detection.',proposals_sha256=sha,precheck=overall,scored=summary,by_corroborating_old_model_count_on_B=collections.Counter(str(sum(v>=.50 for v in p['existing'].values())) for p in consider if p['existing']),sec=time.monotonic()-stamps,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
if __name__=='__main__':score()
