"""Held native object/soft-background pairs. No new model fitting, no H600."""
from run import *
from collections import defaultdict,Counter
sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
import census
def main():
 assert Path.cwd()==R and os.environ.get('CUDA_VISIBLE_DEVICES')==''
 root=D/'native';root.mkdir(exist_ok=True);rr=root/'shards';rr.mkdir(exist_ok=True)
 groups=census.load('S')['scene_groups'];a,b=census.load('A'),census.load('B');banks={k:census.load(k) for k in 'FRD'};banks['F']=banks['F']['rows']
 excluded={p[0] for p in json.loads((D/'plan.json').read_text())['images']}; assert len(excluded)==96;assert not ({groups[Path(e['file_name']).stem] for e in a['images']}&{groups[Path(e['file_name']).stem] for e in b['images']})
 gt=defaultdict(list)
 for x in b['annotations']:
  if not x['iscrowd']:gt[x['image_id']].append(x)
 state=np.load(D/'eval/states.npz')
 plan=[im for im in b['images'] if str(groups[Path(im['file_name']).stem]) not in excluded]; rows=[]; ctr=Counter();tic=time.monotonic();scanned=set()
 for idx,im in enumerate(plan):
  name=Path(im['file_name']).stem;scene=str(groups[name]);scanned.add(scene);f=rr/(str(im['id'])+'.json')
  if f.exists():
   saved=json.loads(f.read_text());assert saved['id']==im['id'];rows.extend(saved['rows']);ctr.update(saved['counts']);continue
  cnt=Counter(); rec=[]; H,W=im['height'],im['width'];v=gt[im['id']];cand=[]
  if len(v):
   c=np.array([x['category_id'] for x in v]);box=np.array([x['bbox'] for x in v]);box[:,2:]+=box[:,:2];box=box/np.array([W,H,W,H])
   for src in 'FRD':
    z=np.array(banks[src][name]);z=z[(z[:,5]>=.1)&(z[:,3:5]>0).all(1)];qb=census.xy(z[:,1:5]); iou=census.iou(box,qb);same=iou*(c[:,None]==z[None,:,0]);pos=np.flatnonzero(same.max(0)>=.5);neg=np.flatnonzero(iou.max(0)<.1)
    for ip in pos:
     for j in neg[z[neg,0]==z[ip,0]]:
      diff=abs(z[ip,5]-z[j,5]);ratio=abs(np.log(np.prod(z[ip,3:5])/np.prod(z[j,3:5])))
      if diff<=.2 and ratio<=np.log(4.):
       cand.append((diff,ratio,src,ip,int(j),int(same[:,ip].argmax()),qb[ip],qb[j],float(z[ip,5]),float(z[j,5])))
  if cand:
   srcpath=R/'datasets/Train2000';rgb=cv2.imread(str(srcpath/'visible'/im['file_name'])); ir0=cv2.imread(str(srcpath/'infrared'/im['file_name'])); assert rgb.shape==ir0.shape and rgb.shape[:2]==(H,W)
   ir=np.rint(ir0.mean(2)).astype(np.uint8);gry=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
   V=cv2.integral(cv2.erode(cv2.morphologyEx((ir>8).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)),np.ones((9,9),np.uint8)),sdepth=cv2.CV_64F)
   used=set();gs=set()
   for diff,ratio,src,ip,j,gi,qa,qb,p0,n0 in sorted(cand,key=lambda t:t[:6]):
    if gi in gs or (src,ip) in used or (src,j) in used:continue
    obs=[]
    for q in (qa,qb):
     x,y,X,Y=q*np.array([W,H,W,H]); bb=(int(np.floor(x)),int(np.floor(y)),int(np.ceil(X)),int(np.ceil(Y)));e=window(bb)
     if min(bb[2]-bb[0],bb[3]-bb[1])<4 or not bounded(e,W,H) or area(e)!=sm(V,e):break
     obs.append([desc(img,bb)[0] for img in (rgb,ir,gry)])
    if len(obs)<2:cnt['filtered_candidate_combinations']+=1;continue
    gs.add(gi);used.update([(src,ip),(src,j)]);ct=v[gi];(r1,i1,g1),(r0,i0,g0)=obs;dr=r1-r0
    pos_noise=int(h(name,src,ip,'identity')[-4:],16)%2
    b1,b0=(i1,i0) if pos_noise else (i0,i1)
    make=lambda m,n:np.r_[dr,m-n,np.abs(g1-m)-np.abs(g0-n)]
    feat={'T':make(i1,i0),'S':make(b1,b0),'rgb':dr,'R':make(g1,g0),'T_shuffle':make(b1,b0)}
    score={}
    for k,x in feat.items():
     fit='T' if k=='T_shuffle' else k
     score[k]=float(np.mean([np.dot(x/state[f'{ff}-{fit}-scale'],state[f'{ff}-{fit}-coef']) for ff in range(4)]))
    score['parent']=float(p0-n0);rec.append(dict(gt=ct['id'],cls=ct['category_id'],source=src,im=im['id'],scene=scene,score=score,p=p0,n=n0))
  dump(f,dict(id=im['id'],rows=rec,counts=cnt));rows.extend(rec);ctr.update(cnt)
  if idx%100==0:print(idx,len(rows),round(time.monotonic()-tic,1),flush=True)
 assert len({r['gt'] for r in rows})==len(rows)
 def stats(q):
  if not q:return {'n':0}
  groups=np.array([r['scene'] for r in q]);u=np.unique(groups);ans={}
  pred=np.array([r['score']['T'] for r in q])>0
  for k in ('T','rgb','S','R','T_shuffle','parent'):
   a=np.array([r['score'][k] for r in q]);ok=a>0;acc=ok.astype(float)+.5*(a==0);nl=np.logaddexp(0.,-a)
   ans[k]=dict(accuracy=float(acc.mean()),scene_accuracy=float(np.mean([acc[groups==s].mean() for s in u])),pair_nll=float(nl.mean()) if k!='parent' else None,T_only_correct=int((pred&~ok).sum()),ref_only_correct=int((~pred&ok).sum()))
  return dict(n=len(q),scenes=len(u),images=len(set(r['im'] for r in q)),mean_abs_source_score_gap=float(np.mean([abs(r['p']-r['n']) for r in q])),arms=ans)
 result=dict(scanned_B700_images=len(plan),scanned_scenes=len(scanned),probe_excluded_subject_scenes=len(excluded),input_sha={k:v[1] for k,v in census.P.items()},counts=ctr,all=stats(rows),parent_misordered=stats([r for r in rows if r['p']<r['n']]),by_class={str(k):stats([r for r in rows if r['cls']==k]) for k in range(12)},by_detector={k:stats([r for r in rows if r['source']==k]) for k in 'FRD'},shard_hash=digest_aggregate(rr))
 dump(root/'summary.json',result);print('DONE',json.dumps(result['all']),flush=True)
def digest_aggregate(rr):return hashlib.sha256(''.join(str(f.name)+digest(f) for f in sorted(rr.glob('*.json'))).encode()).hexdigest()
if __name__=='__main__':main()
