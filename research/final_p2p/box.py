from probe import *
from collections import defaultdict,Counter
def gt(split):
 c=cmod();db=c.load(split);images={i['id']:i for i in db['images']};out=defaultdict(list)
 for a in db['annotations']:
  if a.get('iscrowd'):continue
  im=images[a['image_id']];x,y,w,h=a['bbox'];W,H=im['width'],im['height'];out[im['file_name']].append([int(a['category_id']),x/W,y/H,(x+w)/W,(y+h)/H])
 return out
def arrays(s):
 z=load(D/(s+'-seal.json'));assert len(z['preds'])==len(roster(s))==96; rows={}
 for r in roster(s):
  fn=r['file'];p=D/'preds'/s/(Path(fn).stem+'.npz');assert z['preds'][fn]==sha(p)
  with np.load(p) as q:rows[fn]={k:q[k] for k in q.files}
 return rows
def feats(r):return np.column_stack((r['ft'].astype('d'),r['xy'].astype('d')))
def build():
 A=arrays('A');labels=gt('A');X=[];Y=[];scene=set();q={r['file']:r['scene'] for r in roster('A')}
 for fn,r in A.items():
  pts=r['xy'];xx=feats(r);bb=[np.array(row[1:]) for row in labels[fn] if row[0]==0];used=set()
  for i,p in enumerate(pts):
   support=[]
   for j,b in enumerate(bb):
    wh=b[2:]-b[:2];ctr=(b[2:]+b[:2])*.5;hh=b[:2]+wh*np.array([.5,.2]);rel=(p-b[:2])/wh
    if (rel>=0).all() and rel[0]<=1. and rel[1]<=.5:support.append((np.linalg.norm((p-hh)/wh),j))
   if not support:continue
   j=min(support)[1]
   if j in used:continue
   used.add(j);b=bb[j];wh=b[2:]-b[:2];ctr=(b[2:]+b[:2])*.5;X.append(xx[i]);Y.append(np.r_[np.log(wh),(ctr-p)/wh]);scene.add(q[fn])
 if len(X)<2:save(D/'insufficient.json',{'matched':len(X),'scenes':len(scene)});return
 x=np.stack(X);y=np.stack(Y);mu=x.mean(0);sc=x.std(0);sc[sc<1e-6]=1.;Z=(x-mu)/sc;ctr=y.mean(0);weights=np.linalg.solve(Z.T@Z+len(x)*np.eye(Z.shape[1]),Z.T@(y-ctr));med=np.median(y,axis=0)
 p=D/'fit.npz'
 if not p.exists():
  t=p.with_suffix('.part');f=t.open('xb');np.savez_compressed(f,mu=mu,sc=sc,W=weights,ctr=ctr,med=med);f.flush();os.fsync(f.fileno());f.close();t.rename(p)
 save(D/'fit.json',{'fit_sha':sha(p),'n_person_matches':len(y),'n_scenes':len(scene),'A':sha(D/'A-seal.json')});B=arrays('B');banks={}
 for fn,r in B.items():
  rows={k:[] for k in 'FTS'};z=((feats(r)-mu)/sc)@weights+ctr
  for i,(p,s) in enumerate(zip(r['xy'],r['score'])):
   for k,yh in [('F',med),('T',z[i])]:
    wh=np.exp(np.clip(yh[:2],-15,0));cc=p+yh[2:]*wh;bb=np.clip(np.r_[cc-wh/2,cc+wh/2],0,1);entry=[0,float(s),*bb]
    if not np.all(bb[2:]>bb[:2]): # preserve paired capacity; degenerate edge output is a miss, not a free replacement
     mid=np.clip(cc,1e-6,1-1e-6);bb=np.r_[mid-1e-7,mid+1e-7];entry=[0,float(s),*bb]
    rows[k].append(entry)
    if k=='T':rows['S'].append([0,float(s),1-bb[2],bb[1],1-bb[0],bb[3]])
  assert len({len(v) for v in rows.values()})==1;banks[fn]=rows
 save(D/'blind-b-boxes.json.gz',banks);save(D/'blind-b-class-seal.json',{'boxes_sha':sha(D/'blind-b-boxes.json.gz'),'B_points':sha(D/'B-seal.json'),'A_fit':sha(D/'fit.json'),'B_GT_used':False})
if __name__=='__main__':build()
