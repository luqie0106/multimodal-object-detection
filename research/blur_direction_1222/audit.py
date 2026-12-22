"""Does blind directional spread predict axes of genuine OOF localization residuals, beyond sensor-family null?"""
from measure import *
sys.path.insert(0,str(R));from census import iou,xy
from relation import getdb
seal=json.loads((D/'blind.json').read_bytes());assert sh(D/'blind.private.json')==seal['seal'];r=json.loads((D/'blind.private.json').read_bytes());names,sc=sset()
truth=getdb(load('B'));bank={'F':load('F')['rows'],'R':load('R'),'D':load('D')}
family=lambda s:'shuming' if s.startswith('shuming') else 'hehe' if s.startswith('hehe') else 'seq' if '_' in s else str(len(s))
def unit(v):return v/(np.linalg.norm(v)+1e-10)
def codes(s):
 z=r['arms'][s]
 if not z or not all(v is not None for v in z):return None
 dirs=np.array([unit(np.array(k[1:3])) for k in z]);return dirs,float(np.hypot(*z[0][1:3])/(z[0][0]+1e-8)),dirs[1]@dirs[2]>=.5
V={s:codes(s) for s in names if codes(s) is not None};familykeys=collections.defaultdict(list)
for s in V:familykeys[family(s)].append(s)
other={}
for g,ss in familykeys.items():
 if len(ss)<2:continue
 for i,s in enumerate(ss):other[s]=ss[(i+max(1,len(ss)//2))%len(ss)]
rows=[];targets=[];geom_c=[0,0]
for s in names:
 gt=truth[s];allbank=np.concatenate([np.array(b[s]) for b in bank.values()]);mat=iou(xy(gt[:,1:]),xy(allbank[:,1:5]));allmx=mat.max(1)
 for k,gg in enumerate(gt):
  if allmx[k]<.5:geom_c[0]+=1;geom_c[1]+=int(s in other)
  if s not in other:continue
  cls=int(gg[0]);x,y,w,h0=gg[1:];dirs,amp,repeat=V[s];ct=int((int((y*576-8)//26)+int((x*1024-8)//26))%2);d=dirs[1+(1-ct)]
  null=V[other[s]][0][1+(1-ct)];targets.append((s,family(s),cls,np.log(w*h0),np.log(w/h0),allmx[k],amp))
  for a,ab in bank.items():
   b=np.array(ab[s]);j=iou(xy(gg[None,1:]),xy(b[:,1:5]))[0]
   ids=np.where((b[:,0]==cls)&(j>=.1))[0]
   if not len(ids):continue
   q=b[ids[np.argmax(b[ids,5])]];v=(q[1:3]-gg[1:3])*np.array([1024,576]);norm=np.dot(v,v)
   if norm<.25:continue
   theta=np.array([v[0]**2-v[1]**2,2*v[0]*v[1]])/norm
   rows.append((s,a,float(theta@d),float(theta@null),repeat))
def desc(v):
 if not len(v):return None
 vec=np.array(v);rng=np.random.default_rng(46);return dict(n=len(v),mean=float(vec.mean()),median=float(np.median(vec)),ci95=np.quantile(vec[rng.integers(0,len(vec),(2000,len(vec)))].mean(1),[.025,.975]).tolist())
orient={}
for a in bank:
 for mode in ['all','repeat_both_halves']:
  g=collections.defaultdict(list)
  for s,arm,t,sham,repeat in rows:
   if arm==a and (mode=='all' or repeat):g[s].append([t,sham,t-sham])
  m=np.array([np.array(v).mean(0) for v in g.values()]);orient[a+'/'+mode]=dict(scenes=len(g),objects=sum(map(len,g.values())),true_cos2=desc(m[:,0]),samefamily_cos2=desc(m[:,1]),paired_delta=desc(m[:,2]))
# For old-stream missingness compare one same-class, same capture family control from a different scene.
# Match before examining spread, using distance in log area + log aspect. Controls may be reused; dedup by scene in interval.
severity={}
for th in [.5,.9]:
 by=collections.defaultdict(list);nd=0;reuse=set();bad=0
 for i,(s,f,c,ar,asp,mx,amp) in enumerate(targets):
  if mx>=th:continue
  ctrl=[(abs(ar-q[3])+.5*abs(asp-q[4]),idx) for idx,q in enumerate(targets) if q[0]!=s and q[1]==f and q[2]==c and q[5]>=th]
  if not ctrl:bad+=1;continue
  _,k=min(ctrl);nd+=1;reuse.add(k);by[s].append(amp-targets[k][6])
 severity[str(th)]=dict(pairs=nd,unique_controls=len(reuse),no_same_family_class_control=bad,mean_scene_diff_miss_minus_control=desc([np.mean(v) for v in by.values()]))
out=dict(images_with_axes=len(V),with_matched_scene=len(other),geometry_missing50_total_and_with_axes=geom_c,SOF='A-trained F R D predictions on B only',conditions=orient,severity=severity,source=sh(Path(__file__)),blind_seal=seal['seal'])
with (D/'audit.json').open('x') as fp:json.dump(out,fp,indent=1,allow_nan=False)
