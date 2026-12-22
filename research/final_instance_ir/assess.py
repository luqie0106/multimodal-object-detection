import sys,os,json,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from run import D,digest,dump
def dset():
 ds=[];cnt={};ng=0
 for ix in range(96):
  f=D/'rows'/('%03d.npz'%ix);assert digest(f)==f.with_suffix('.sha256').read_text().strip()
  with np.load(f,allow_pickle=False) as a:
   ng+=int(a['n_gt'])
   for k,v in json.loads(str(a['counts'])).items():cnt[k]=cnt.get(k,0)+v
   for j in range(len(a['aid']) if 'aid' in a else 0):ds.append(dict(idx=ix,scene=str(a['scene']),**{k:a[k][j] for k in list(a.files) if k not in ['idx','scene','n_gt','counts']}))
 assert sum(cnt.values())+len(ds)==ng
 return {k:np.asarray([u[k] for u in ds]) for k in ds[0]},cnt,ng
def combined(d,a,b):
 return np.column_stack([d['rgb'],a-b,np.abs(d['rgbt']-a)-np.abs(d['rgbb']-b)])
def pairs(p,d,k,fit,idx):
 if k=='rgb':return d['rgb'][idx]
 if k=='T':return combined(d,d['irt'],d['irb'])[idx]
 if k in ['R','S']:
  if k=='R':a,b=d['rgbt'],d['rgbb']
  else:
   flip=(d['flip']==1)[:,None]
   a=np.where(flip,d['irt'],d['irb']);b=np.where(flip,d['irb'],d['irt'])
  return combined(d,a,b)[idx]
 raise ValueError(k)
def swap(d,ix,donors):
 return np.column_stack([d['rgb'][ix],d['irt'][donors]-d['irb'][donors],np.abs(d['rgbt'][ix]-d['irt'][donors])-np.abs(d['rgbb'][ix]-d['irb'][donors])])
def main():
 d,c,n=dset();nr=len(d['aid']);probs={k:np.full(nr,np.nan) for k in ('rgb','T','S','R','T_shuffle','T_reverse','T_xscene','valid')};probs['valid'][:]=.5
 weak=np.zeros(nr,dtype=bool); folds={};states={}
 for f in range(4):
  train=np.flatnonzero(d['idx']%4!=f);hold=np.flatnonzero(d['idx']%4==f);weak[hold]=d['contrast'][hold]<=np.median(d['contrast'][train])
  folds[str(f)]={'train':len(train),'hold':len(hold),'rgbcontrast_train_median':float(np.median(d['contrast'][train]))}
  for k in ('rgb','T','S','R'):
   xt=pairs(None,d,k,True,train);xx=pairs(None,d,k,False,hold);scale=np.sqrt(np.mean(xt.astype(float)**2,axis=0));scale[scale<1e-7]=1.
   x=np.vstack([xt/scale,-xt/scale]);y=np.r_[np.ones(len(xt)),np.zeros(len(xt))]
   def obj(w):
    v=x@w
    return np.sum(np.logaddexp(0.,v)-y*v)+.5*np.dot(w,w),x.T@(expit(v)-y)+w
   h=minimize(obj,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
   assert h.success,(h.message,f,k)
   pred=lambda X:expit((X/scale)@h.x)
   probs[k][hold]=pred(xx);states[f'{f}-{k}-coef']=h.x;states[f'{f}-{k}-scale']=scale
   if k=='T':
    probs['T_shuffle'][hold]=pred(pairs(None,d,'S',False,hold))
    probs['T_reverse'][hold]=pred(combined(d,d['irb'],d['irt'])[hold])
    ix=[];donors=[]
    for j in hold:
     ind=train[d['cls'][train]==d['cls'][j]]
     if len(ind):
      off=np.abs(np.log(d['area'][ind]/d['area'][j]));q=ind[np.lexsort((d['aid'][ind],off))[0]];assert d['idx'][j]!=d['idx'][q];ix.append(j);donors.append(q)
    if ix:probs['T_xscene'][ix]=pred(swap(d,ix,donors))
 def stats(mask):
  ix=np.flatnonzero(mask);out={}
  for k in probs:
   sel=ix[np.isfinite(probs[k][ix])]; p=np.clip(probs[k][sel],1e-12,1.-1e-12);pt=np.clip(probs['T'][sel],1e-12,1.-1e-12);g=d['idx'][sel];groups=np.unique(g)
   if not len(sel):continue
   ok=(p>.5)+.5*(p==.5);tok=(pt>.5)+.5*(pt==.5);dll=np.log(pt)-np.log(p)
   scene=np.asarray([[np.mean(z[g==j]) for z in [ok,tok-ok,dll]] for j in groups])
   out[k]=dict(n=len(sel),scenes=len(groups),accuracy=float(ok.mean()),nll=float(-np.mean(np.log(p))),T_minus_ref_acc=float(np.mean(tok-ok)),ref_minus_T_nll=float(dll.mean()),scene_avg_acc=float(scene[:,0].mean()),scene_T_minus_ref_acc=float(scene[:,1].mean()),scene_ref_minus_T_nll=float(scene[:,2].mean()),scenes_improved_equal_hurt=[int((scene[:,2]>1e-9).sum()),int((np.abs(scene[:,2])<=1e-9).sum()),int((scene[:,2]<-1e-9).sum())],T_only_correct=int(((tok==1)&(ok==0)).sum()),ref_only_correct=int(((tok==0)&(ok==1)).sum()))
  return out
 biggest=int(np.bincount(d['idx']).argmax()); groups={'all':np.ones(nr,bool),'low_RGB_contrast':weak,'high_RGB_contrast':~weak,'drop_largest_scene':d['idx']!=biggest,'no_light_car':~np.isin(d['cls'],[6,8])}
 for k in np.unique(d['cls']):groups['class_'+str(k)]=d['cls']==k
 for name,obj in [('predict.npz',dict(aid=d['aid'],idx=d['idx'],weak=weak,**probs)),('states.npz',states)]:
  f=D/'eval'/name
  if f.exists():
   with np.load(f) as a:
    for k in obj:assert np.array_equal(obj[k],a[k],equal_nan=True)
  else:
   tmp=f.with_suffix('.tmp')
   with tmp.open('xb') as w:np.savez_compressed(w,**obj);w.flush();os.fsync(w.fileno())
   tmp.replace(f)
  with np.load(f) as a:
   for k in obj:assert np.array_equal(obj[k],a[k],equal_nan=True)
 z={'total_GT':n,'usable':nr,'counts_excluded':c,'largest_scene_GT':int(sum(d['idx']==biggest)),'mean_abs_RGB_mean_difference_raw':float(d['lumdiff'].mean()),'folds':folds,'summary':{k:stats(m) for k,m in groups.items()},'fit_state_sha256':digest(D/'eval/states.npz'),'predictions_sha256':digest(D/'eval/predict.npz')}
 dump(D/'eval/summary.json',z);print(json.dumps({k:z[k] for k in ['total_GT','usable','counts_excluded']},indent=1));print(json.dumps(z['summary']['all'],indent=1))
if __name__=='__main__':main()
