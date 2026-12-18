from collections import Counter
from dataclasses import replace
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from e05_competition_eval import Box,CLASSES,IOU_THRESHOLDS,iou,valid_box

R=ROOT/'runs/research'
CORE=R/'mature-replay-20261217a/joint/core.py'
HIGH=R/'ecdet-highres-fullimage-recovery-20261217a/result/1280-clock'
Q=R/'hybrid-qf-b2-20261218a/candidates.json.gz'
PREP=R/'hybrid-qf-b2-guidance-h600-prep-20261218a/prepared'
PIN={'core':'59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea',
     'meta':'edc026a75d5d50232f797135004ec020df8b3d32d62b1ac807e40edf7ae77e80',
     'high':'39c84f544bc5c82a5525acf2baf90c5bd1353bb3b321e3527a831ede3705530a',
     'q':'42c813e597f86e528c8e65feacc4adc4c6bdf3b469cec8edeca7ee7996ad0c98',
     'id':'f37203a873ba56e7d39203e264711a1b7a88588fa9835d3913b5e5abfed173d0',
     'native':'9d60ad066bc1efcd530943975f17bb60c358e74fd1d51e1d46a8f5ed0bf0f783'}
ARMS=('REF','A','B','AB')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def read(p,key):
 assert sha(p)==PIN[key],p
 with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)

def box(r):
 assert len(r)==6 and int(r[0])==r[0]
 b=Box(int(r[0]),tuple(r[1:5]),float(r[5]));assert valid_box(b),r
 return b

def row(b):return [b.category,*b.xywh,b.confidence]

def original():
 assert not os.environ['CUDA_VISIBLE_DEVICES'] and len(os.sched_getaffinity(0))==1
 assert sha(CORE)==PIN['core']
 tree=ast.parse(CORE.read_text())
 nodes=[n for n in tree.body if not(isinstance(n,ast.Assert) and 'sched_getaffinity' in ast.unparse(n))]
 ns={'__name__':'sealed_mature','__file__':str(CORE)}
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(CORE),'exec'),ns)
 return ns

def score(out,namespace,stems,h145,bank,bset,preds):
 P,E,Ev=map(namespace.get,('P','E','Ev'));sp=namespace['spec']
 p=out/'sealed-outputs.json.gz'; assert not p.exists()
 with gzip.open(p,'wt',compresslevel=2) as f:
  json.dump({'stems':stems,'arms':{a:{n:[row(b) for b in pp[n]] for n in stems} for a,pp in preds.items()}},f,separators=(',',':'),allow_nan=False)
 (out/'seal.json').write_text(json.dumps({'sha256':sha(p),'scope':'H371','input_pins':PIN},indent=2)+'\n')
 sys.path.insert(0,str(R/'ap-preservation-a-20261216a'));import assess as S
 S.ledger.Counter=Counter
 rec=sp['truth'];raw=P.read(Ev.checked(ROOT,rec))
 for key in rec.get('selector','').split('.'):
  if key:raw=raw[key]
 assert set(raw)==set(namespace['stems'])
 gt=E.unpack({n:raw[n] for n in stems}); del raw
 fold=namespace['fold']
 doc=P.read(Ev.checked(ROOT,sp['folds']))['folds']
 group={r['stem']:str(r['scene']) for fr in doc for r in fr}
 allg=sorted({group[n] for n in stems}); gs={g:i for i,g in enumerate(allg)}
 si=np.array([gs[group[n]] for n in stems])
 boot=np.random.default_rng(20261207).multinomial(len(gs),np.full(len(gs),1/len(gs)),size=600)[:,si]
 ws=np.vstack([np.ones(len(stems),int),boot,*[np.array([fold[n]==i for n in stems]) for i in range(5)],np.array([n in h145 for n in stems])])
 cnt=np.array([np.bincount([b.category for b in gt[n]],minlength=12) for n in stems])
 keys={(n,j):i for i,(n,j) in enumerate((n,j) for n in stems for j in range(len(gt[n])))}
 ev={a:S.assess_arm(pp,gt,stems,ws,cnt,keys,None,a) for a,pp in preds.items()}
 scores={a:{'overall':x['ap'][0],'H145':x['ap'][-1],'class_AP':x['per_class'].mean(1),'rows':int(x['lengths'].sum())} for a,x in ev.items()}
 ap={a:z['ap'] for a,z in ev.items()}
 def s(x):return {'delta':x[0],'ci95':np.quantile(x[1:601],[.025,.975],axis=0),'five_fold':x[601:606,0],'H145':x[-1]}
 dif={f'{a}-{b}':s(ap[a]-ap[b]) for a,b in [('A','REF'),('B','REF'),('AB','REF'),('AB','A'),('AB','B')]}
 dif['I']=s(ap['AB']-ap['A']-ap['B']+ap['REF'])
 dif['D']=s(ap['AB']-np.maximum.reduce([ap['A'],ap['B'],ap['REF']]))
 final={a:x['winners']>=0 for a,x in ev.items()}
 signed={}
 for a in ARMS[1:]:
  signed[a]={'new_GT':(final[a]&~final['REF']).sum(0),'lost_GT':(final['REF']&~final[a]).sum(0)}
 a,b,r,j=map(final.get,('A','B','REF','AB'))
 cross={'A_only_gain_not_B':(a&~b&~r).sum(0),'B_only_gain_not_A':(b&~a&~r).sum(0),
        'AB_retain_A_only':(j&a&~b&~r).sum(0),'AB_retain_B_only':(j&b&~a&~r).sum(0),
        'AB_gain_neither_single':(j&~a&~b&~r).sum(0)}
 raw_x={k:np.zeros(10,dtype=int) for k in ['1280_only_vs_old_XFinal','B2_strict_rows','B2_strict_rows_without_1280_or_old_XFinal','raw_A_B_shared_not_old_XFinal']}
 def best(seq,b):
  return max((iou(z.xyxy,b.xyxy) for z in seq if z.category==b.category),default=0.)
 for n in stems:
  for q in gt[n]:
   x=best(bank['old'][n],q); h=best(bank['1280'][n],q); v=best(bset[n],q)
   for i,t in enumerate(IOU_THRESHOLDS):
    raw_x['1280_only_vs_old_XFinal'][i]+=h>=t>x
    raw_x['B2_strict_rows'][i]+=v>=t
    raw_x['B2_strict_rows_without_1280_or_old_XFinal'][i]+=v>=t>max(x,h)
    raw_x['raw_A_B_shared_not_old_XFinal'][i]+=min(h,v)>=t>x
 np.savez_compressed(out/'locked_e05_ledger.npz',stems=stems,**{a+'_'+k:z[k] for a,z in ev.items() for k in ('ap','winners','per_class','lengths')})
 return dict(images=len(stems),scenes=len(gs),GT=int(cnt.sum()),H145=len(h145),scores=scores,contrasts=dif,
             strict=signed,directional_overlap=cross,raw_coverage=raw_x,prediction_sha256=sha(p),
             full_AP_labels=S.META)

def main(out):
 t=time.monotonic();c=time.process_time()
 ns=original();names=ns['labels']; ix=names.index('XFinal'); assert len(names)==25
 ns['switch']('P13E2');ww=ns['ww'].tolist();assert ww[ix]==4. and sum(ww)==42.5
 ap11=read(HIGH/'metadata.json','meta')
 assert ap11['side']==1280 and ap11['updates']==7569 and ap11['model_sha256']=='a55e9624558587c19d089e9b077049751460e8c108cc44fe88c70a951eef04ac'
 repl=ns['take'](read(HIGH/'fixed_pool/ecdet-rows.json.gz','high'),thr=.7,minp=.001)
 identity=read(PREP/'identity.json','id'); oldnative=read(PREP/'dense_native.json.gz','native'); q=read(Q,'q')
 stems=[n for n in ns['stems'] if n in q];h145=set(identity['novel'])
 assert set(stems)==set(q)==set(identity['old']) and len(stems)==371 and len(h145)==145 and h145<=set(stems)
 assert identity['train_image_overlap']==0 and set(identity['val'])==set(ns['stems']) and len(set(identity['missing']))==229
 bset={}; lineage={}; cnt=Counter()
 for n in stems:
  assert q[n]['NATIVE']==oldnative[n]
  assert len(q[n]['NATIVE'])<=100 and len(q[n]['GUIDANCE'])<=100
  nrows={tuple(row(box(r))) for r in q[n]['NATIVE']}
  geos={r[:5] for r in nrows};guides=[box(r) for r in q[n]['GUIDANCE']]
  seen=set(); z=[];rr=[]
  for j,b in enumerate(guides):
   v=tuple(row(b));k=v[:5]
   if v in nrows:cnt['guidance_exact_old']+=1;seen.add(v);continue
   if k in geos:cnt['same_geometry_rescore']+=1;continue
   assert all(k!=tuple(row(a)[:5]) for a in z),('duplicate new geometry',n,j)
   z.append(b);rr.append((j,v))
  cnt['native_rows_absent_from_guidance']+=len(nrows-seen)
  cnt['new_box_rows']+=len(z);cnt['active_images']+=bool(z)
  bset[n]=z;lineage[n]=rr
 assert cnt['new_box_rows']>0,'no real reserve rows'
 with gzip.open(out/'strict_B2_rows.json.gz','wt',compresslevel=2) as f:
  json.dump({'guidance_sha':PIN['q'],'rows':lineage},f,separators=(',',':'),allow_nan=False)
 print('Identity exact; genuine output rows',dict(cnt),flush=True)
 del q,oldnative
 preds={a:{} for a in ARMS};bank={'1280':repl,'old':ns['streams'][ix][1]}
 for j,n in enumerate(stems,1):
  p=[z[n] for _,z,_ in ns['streams']]
  # Original RC witnesses always come from fixed R6/R7, never the additional stream.
  ws=[p[ns['ix'][k]] for k in ('R6','R7')]
  def compose(args,weights):
   f=ns['fuse'](args,.75,weights)
   pl,k=ns['make_pool'](f,ns['c4'][n],ns['best'][n],sum(weights),ns['cfg']['best_weight'])
   cj=np.clip(ns['heads'][ns['fold'][n]].predict(ns['pool_features'](pl,*ws,k,'TransferExpanded')),.001,1.)
   return ns['submit'](ns['nms']([replace(b,confidence=float(np.sqrt(b.confidence*z))) for b,z in zip(pl,cj)],.90),0)
  ref=compose(p,ww);assert ref==ns['refs']['P13E2'][n],('REF identity',n)
  a=p.copy();a[ix]=repl[n]
  preds['REF'][n]=ref;preds['A'][n]=compose(a,ww)
  if bset[n]:
   preds['B'][n]=compose(p+[bset[n]],ww+[2.])
   preds['AB'][n]=compose(a+[bset[n]],ww+[2.])
  else:
   preds['B'][n]=ref;preds['AB'][n]=preds['A'][n]
  if j%75==0:print('exact REF + 3 arms',j,flush=True)
 res=score(out,ns,stems,h145,bank,bset,preds)
 ru=resource.getrusage(resource.RUSAGE_SELF)
 res.update(scope='Retrospective H371 only; no production or Test1000',candidate_rows=dict(cnt),
            guidance_rows_sha256=sha(out/'strict_B2_rows.json.gz'),cpu_s=time.process_time()-c,
            wall_s=time.monotonic()-t,gpu_s=0,peak_RSS_KiB=ru.ru_maxrss)
 (out/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
 print('Finished',res['cpu_s'],res['wall_s'],res['peak_RSS_KiB'],flush=True)
if __name__=='__main__': main(Path(sys.argv[1]))
