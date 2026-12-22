"""Train1400-only diagnostic; frozen reliable RGB/IR matches + independent median uint16 stereo-depth target.
No new IR registration, no object detector, no GPU; no test/evaluation pictures.
"""
from pathlib import Path
import csv,collections,json,io,hashlib,itertools,os,resource,time
import cv2,numpy as np
from scipy.stats import spearmanr
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/stereo-depth'
assert Path.cwd()==R and os.environ.get('CUDA_VISIBLE_DEVICES')==''
cv2.setNumThreads(1);start=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def h(s):return int(hashlib.sha256(s.encode()).hexdigest()[:16],16)
p,q=D/'old-real.jsonl',D/'old-local.csv'
assert sha(p)=='8cf80bf9674b77372a12a0fd5da18d48bb722f23c162dc4bffcab2dfd5419bb2' and sha(q)=='10c2c479db3153d8cdb866d2bfc3456a56f8035bfa4cd871e5e923fb13a4fdfc'
raw={r['stem']:r for r in map(json.loads,p.read_text().splitlines())};csvs=collections.defaultdict(list)
for r in csv.DictReader(io.StringIO(q.read_text())):
 if r['is_null']=='0':csvs[r['stem']].append(r)
assert len(csvs)==363 and sum(map(len,csvs.values()))==1179;cts=collections.Counter(); families=collections.Counter();allpairs=[]
for s,rs in csvs.items():
 a=raw[s];L=a['local'];assert len(rs)==len(L)
 kc=[]
 for c,r in zip(rs,L):
  assert c['scene']==a['scene'] and int(c['cls'])==int(r['cls']) and abs(float(c['size_in'])-r['size_in'])<=.051 and c['status']==r['status']
  if c['reliable']=='1':
   assert abs(r['sx_in']-float(c['sx_in']))<.0051 and abs(r['sy_in']-float(c['sy_in']))<.0051;kc.append(r)
 cts['reliable_boxes']+=len(kc)
 if len(kc)<2:continue
 cts['eligible_before_depth_scenes']+=1;cts['eligible_before_depth_pairs']+=len(kc)*(len(kc)-1)//2
 depath=list((R/'datasets/Train2000/depth').glob(s+'.*'));assert len(depath)==1
 dep=cv2.imread(str(depath[0]),cv2.IMREAD_UNCHANGED);assert dep is not None and dep.shape[:2]==(a['H'],a['W'])
 if dep.dtype!=np.uint16 or dep.ndim!=2:
  cts['non16bit_scenes']+=1;continue
 tab=[]
 for r in kc:
  x,y,w,hh=[r[k] for k in ('cx','cy','bw','bh')];H,W=dep.shape
  x1=max(0,int(np.floor(x-w/4)));x2=min(W,int(np.ceil(x+w/4)));y1=max(0,int(np.floor(y-hh/4)));y2=min(H,int(np.ceil(y+hh/4)))
  roi=dep[y1:y2,x1:x2];ok=roi[(roi!=0)&(roi!=65535)]
  if len(ok)<16 or len(ok)<.5*roi.size:
   cts['no_reliable_depth_roi']+=1;continue
  dd=np.percentile(ok,[25,50,75]);assert dd[0]>0
  feat=np.r_[np.log(w/W),np.log(hh/H),x/W,y/H,np.eye(12)[int(r['cls'])]]
  disp=np.array([r['sx_in'],r['sy_in']]);tab.append((feat,disp,dd))
 if len(tab)<2:continue
 sid=str(a['scene']);perm=np.random.default_rng(h('fixed-matched-scamble46|'+sid)).permutation(len(tab))
 # Do not force swaps in every 2-box scene; forced swapping always flips the sign and is learnable.
 for i,j in itertools.combinations(range(len(tab)),2):
  f1,m1,z1=tab[i];f2,m2,z2=tab[j];y=np.log(z2[1]/z1[1])
  if y==0:cts['equal_median_pairs']+=1;continue
  reliable=bool(z1[2]<z2[0] or z2[2]<z1[0])
  allpairs.append((sid,a['family'],f2-f1,m2-m1,tab[perm[j]][1]-tab[perm[i]][1],y,reliable))
 families[a['family']]+=1
r=allpairs; sid=np.array([z[0] for z in r]);fa=np.array([z[1] for z in r]);base=np.stack([z[2] for z in r]);t=np.stack([z[3] for z in r]);s=np.stack([z[4] for z in r]);y=np.array([z[5] for z in r]);strict=np.array([z[6] for z in r]);df=collections.Counter(sid);w=np.array([1/df[sid0] for sid0 in sid]);fold=np.array([h('heldout46|'+ss)%5 for ss in sid]);assert len(set(fold))==5
def evaluate(mask,pred):
 v=y[mask];ww=w[mask];q=pred[mask];ng=np.sign(q)==np.sign(v);return dict(n=int(mask.sum()),scenes=len(set(sid[mask])),concordance=float((ng.float() if hasattr(ng,'float') else ng.astype(float)).mean()),scene_weighted_concordance=float(np.average(ng,weights=ww)),scene_weighted_MAE_logdepth=float(np.average(abs(v-q),weights=ww)),spearman=float(spearmanr(v,q).statistic))
preds={};results={}
for a,x in [('ordinary',np.c_[base,np.zeros_like(t)]),('true',np.c_[base,t]),('scrambled',np.c_[base,s]),('disparity_only',t),('disparity_scrambled_only',s)]:
 pp=np.full(len(y),np.nan);bpars=[]
 for k in range(5):
  tr=fold!=k;te=~tr;ft=x[tr];ww=w[tr];scl=np.sqrt(np.average(ft**2,axis=0,weights=ww));scl[scl<1e-7]=1.
  z=ft/scl;# Difference regression with antisymmetry guaranteed; zero intercept. All main arms have equal dimension.
  V=z.T@(ww[:,None]*z);b=np.linalg.solve(V+np.eye(x.shape[1]),z.T@(ww*y[tr]));pp[te]=(x[te]/scl)@b;bpars.append(b[-2:].tolist())
 assert np.isfinite(pp).all();preds[a]=pp
 results[a]=dict(all=evaluate(np.ones(len(y),bool),pp),nonoverlapping_depth_IQR=evaluate(strict,pp),standardized_last_two_coefficients=bpars)
ds={}
for b in ['ordinary','scrambled']:
 dif=np.full(5,np.nan)
 for k in range(5):
  mask=fold==k;dif[k]=evaluate(mask,preds['true'])['scene_weighted_concordance']-evaluate(mask,preds[b])['scene_weighted_concordance']
 scma=np.array([np.mean(abs(y[sid==u]-preds[b][sid==u])-abs(y[sid==u]-preds['true'][sid==u])) for u in sorted(set(sid))]);ssign=np.array([np.mean(((y[sid==u]*preds['true'][sid==u])>0).astype(float)-((y[sid==u]*preds[b][sid==u])>0).astype(float)) for u in sorted(set(sid))]);rng=np.random.default_rng(46);rep=rng.integers(0,len(scma),(2000,len(scma)))
 ds[b]=dict(true_minus_fold_concordance=dif.tolist(),paired_scene_MAE_reduction=float(scma.mean()),scene_MAE_95CI=np.quantile(scma[rep].mean(1),[.025,.975]).tolist(),true_minus_scene_concordance=float(ssign.mean()),scene_concordance_95CI=np.quantile(ssign[rep].mean(1),[.025,.975]).tolist())
# Keep the real design matrix/receipts on NVMe, not in Git.
with (D/'private-scene-pairs.npz').open('xb') as fp:np.savez_compressed(fp,scene=sid,family=fa,fold=fold,ordinary=base,true=t,sham=s,logdepth=y,strict=strict,**{'pred_'+a:z for a,z in preds.items()})
out=dict(source=sha(Path(__file__)),archived=[sha(p),sha(q)],private=sha(D/'private-scene-pairs.npz'),counts=dict(cts),scene_families=dict(families),unique_images=363,eligible_scenes=len(set(sid)),eligible_pairs=len(y),nonoverlap_pairs=int(strict.sum()),median_abs_displacement_difference_xy=np.median(abs(t),0).tolist(),results=results,contrast=ds,wall_s=time.monotonic()-start,CPU_s=time.process_time(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
with (D/'result.json').open('x') as fp:json.dump(out,fp,sort_keys=True,indent=1,allow_nan=False)
