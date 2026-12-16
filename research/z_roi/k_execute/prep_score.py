"""Asset admission and the only locked H600 scoring. Reuses mature H2 WBF and E05."""
import collections, gzip, json, os, pickle, sys
from pathlib import Path
import numpy as np
from importlib.metadata import version
from types import SimpleNamespace

from contract import *
assert not os.environ['CUDA_VISIBLE_DEVICES'] and 'MMD_GPU_LOCK_FD' not in os.environ
assert sys.executable==str(CPU) and version('numpy')=='1.26.4' and version('ensemble-boxes')=='1.0.11'
b=get_upstream_score();ref=b.ref;c=b.c;s=b.s
from common import windows
assert sha(B_SRC/'common.py')==read(B_SRC/'ready.json')['files_sha256']['common.py']


def prepare():
 hashes={}
 for p,k in PROTECTED.items():
  st=stamp(p);assert sha(p)==k and stamp(p)==st,str(p)
  hashes[str(p)]=dict(sha256=k,stat=st)
 rec=read(FA/'run_receipt.json')
 assert rec['status']=='passed'
 x=rec['attempts'][-1];guard=x['ema_step_guard']
 assert x['final_checkpoint_sha256']==PROTECTED[CK] and x['source_root']==str(UP)
 assert x['config']==str(CFG) and x['config_sha256']==PROTECTED[CFG]
 assert x['formal_epochs']==50 and not x['loop_summary']['best_reload'] and not x['test1000_read']
 assert x['training_loop_policy']=='mmd-fixed-final-ema-no-best-reload-v1'
 assert guard['optimizer_steps']==guard['ema_updates']==35000 and guard['ema_calls_without_step']==0
 assert x['data_contract']['train']['sha256']==PROTECTED[TRAIN] and x['data_contract']['train']['images']==1400
 assert x['final_export']['ema_used'] and x['final_export']['raw_sha256']==PROTECTED[F] and x['amp_dtype']=='bfloat16'
 ann=read(ANN)
 # No scoring, inspection, or use of labels in window planning.
 frames={Path(z['file_name']).stem:z for z in ann['images']}
 tr={Path(z['file_name']).stem for z in read(TRAIN)['images']}
 assert len(frames)==600 and len(tr)==1400 and not set(frames)&tr
 hx=np.load(H2/'scores.npz',allow_pickle=False)
 assert set(hx.files)>={'image','box','category','W0'}
 i=hx['image'];box=hx['box'];cat=hx['category'];conf=hx['W0']
 assert i.shape==cat.shape==conf.shape==(60000,) and box.shape==(60000,4)
 names=list(map(str,i[::100]));assert set(names)==set(frames) and len(set(names))==600
 f=read(F);raw=f['rows'];r=read(R);d=read(D)
 assert set(raw)==set(r)==set(d)==set(frames)
 assert {Path(v).stem for v in f['images'].values()}==set(frames)
 assert sum(map(len,raw.values()))==179987
 plans={};bank={'F':{},'R0':{},'D':{}};old={};old_origin={};sm={}
 for j,n in enumerate(names):
  for role,inrows in [('F',raw[n]),('R0',r[n]),('D',d[n])]:
   bank[role][n]=ref.nms(ref.tagged(inrows,role))
  fn=frames[n];w,h=fn['width'],fn['height']
  p=Path(fn['file_name'])
  assert not p.is_absolute() and '..' not in p.parts and (RGB/p).resolve().is_relative_to(RGB.resolve())
  assert (RGB/p).is_file() and w>0 and h>0
  fr=bank['F'][n]
  ids={id(v):tag[0][1] for v,tag in fr}
  ss=ref.top_predictions(ref.only(fr)); sm[n]=ss
  best=min((x for x in ss if x.confidence>=.05 and 16<=1024*max(x.xywh[2:])<=128),
           key=lambda v:(-v.confidence,ids[id(v)]),default=None)
  plans[n]=None if best is None else dict(window=windows(w,h,best.xywh)['K'],origin=ids[id(best)],size=(w,h))
  pred,member,_=b.member_rows('F0',n,bank,fr)
  p=pred[:100]; old[n]=p;old_origin[n]=member
  ix=slice(100*j,100*(j+1))
  assert len(p)==100 and all(x==n for x in i[ix]),n
  assert np.array_equal(np.asarray([x.xywh for x in p]),box[ix]),('historic W0 coordinates',j,n)
  assert np.array_equal(np.asarray([x.category for x in p]),cat[ix]),('historic W0 categories',j,n)
  assert np.array_equal(np.asarray([x.confidence for x in p]),conf[ix]),('historic W0 scores',j,n)
 assert len(old)==600
 npz=H2/'result.json'
 assert read(npz)['H']['paths']=={str(p):PROTECTED[p] for p in (F,R,D)}
 with (JOB/'parents.pkl').open('xb') as h:pickle.dump((bank,old,old_origin,sm),h,protocol=5)
 write(JOB/'metadata.json',dict(images=[frames[n] for n in names],annotations=[],categories=ann['categories']))
 write(JOB/'windows.json',dict(frames=plans,routed=sum(p is not None for p in plans.values())))
 write(JOB/'identity.json',dict(verified=hashes,baseline_historical_rows=60000,whole_image_forwards=0,
       bank_sha=sha(JOB/'parents.pkl'),window_sha=sha(JOB/'windows.json'),metadata_sha=sha(JOB/'metadata.json'),
       H2_score_cpu_env=dict(numpy=version('numpy'),ensemble_boxes=version('ensemble-boxes'),binary=sys.executable)))
 print('LOCKED_REF_OK',len(old),'ROUTED',sum(p is not None for p in plans.values()),flush=True)


def run():
 assert read(JOB/'admission.json')['passed']
 pr=read(JOB/'identity.json');fo=read(JOB/'forward.json')
 assert fo['images']==600 and fo['whole_image_forwards']==0 and 0<fo['actual_roi_forwards']<=600
 assert fo['crop_sha']==sha(JOB/'crops.jsonl.gz') and fo['window_sha']==sha(JOB/'windows.json')==pr['window_sha']
 assert pr['bank_sha']==sha(JOB/'parents.pkl') and pr['verified'][str(ANN)]['stat']==stamp(ANN)
 plans=read(JOB/'windows.json')['frames']
 with (JOB/'parents.pkl').open('rb') as f:bank,old,old_origin,olds=pickle.load(f)
 names,gt,dims=c.annotation('H')
 assert len(names)==600 and list(plans)==names and list(old)==names
 assert sum(map(len,gt.values()))==4028
 _,grp,draws,masks=c.partition(names,gt,'H')
 assert len(set(grp.values()))==364 and len(draws)==600
 scenes=sorted(set(grp.values()))
 W=np.vstack([np.ones(600,dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
               *[np.array([int(grp[n]!=g) for n in names]) for g in scenes]])
 chosen={}
 for k in ('A','B','new'):
  mask=masks[k].astype(bool);gids,inv=np.unique(np.array([grp[n] for n in names])[mask],return_inverse=True)
  ng=len(gids);rs=np.random.default_rng(20261207).multinomial(ng,np.full(ng,1/ng),size=600)[:,inv]
  ww=np.zeros((600,600),int);ww[:,mask]=rs
  chosen[k]=len(W);W=np.vstack((W,mask[None].astype(int),ww))
 main={};sing={};nms={};origin={}
 per={'F0':{'raw':{},'after_edge':{},'pre':{},'wbf':{},'top100':{}},'K':{'raw':{},'after_edge':{},'pre':{},'wbf':{},'top100':{}}}
 raw=read(F)['rows']
 with gzip.open(JOB/'crops.jsonl.gz','rt') as f:
  for n in names:
   base=ref.tagged(raw[n],'F')
   if plans[n] is not None:
    nn,allrows=json.loads(next(f));assert nn==n and len(allrows)==300
   else: allrows=[]
   tagged=[]
   for flat,_,_,row,status in allrows:
    if row is None:continue
    assert int(row[0])==flat%12
    tagged.append(((ref.tagged([row],'K')[0][0],(('K',int(flat)),)),status))
   a=base+[p for p,_ in tagged];filterd=base+[p for p,t in tagged if t=='kept']
   x=ref.nms(filterd);allp,orig,_=b.member_rows('K',n,bank,x)
   kp=allp[:100]
   if plans[n] is None: assert kp==old[n] and ref.only(x)==ref.only(bank['F'][n]),n
   main[n]=kp;sing[n]=ref.top_predictions(ref.only(x)); nms[n]=ref.only(x);origin[n]=orig
   for role,pairs in (('K',(ref.only(a),ref.only(filterd),nms[n],allp,kp)),
                     ('F0',(ref.only(base),ref.only(base),ref.only(bank['F'][n]),old[n],old[n]))):
    for k,v in zip(per[role],pairs):per[role][k][n]=v
  assert next(f,None) is None
 formal={};aps={};by={}
 for k,p in {'pool:F0':old,'pool:K':main,'single:F0':olds,'single:K':sing}.items():
  obs=b.ledger.eval_exact(gt,p);formal[k]=obs
  aps[k],by[k]=ref.exact_arrays(p,gt,names,W)
  assert abs(aps[k][0,0,0]-100*obs['metrics']['mAP50-95'])<1e-7
  print('OFFICIAL',k,aps[k][0,0,0],flush=True)
 expected=read(H2/'result.json')['arms']['W0']['overall']['ap_pct']
 assert np.max(np.abs(aps['pool:F0'][0,0]-expected))<1e-7,('H2 AP point',aps['pool:F0'][0,0],expected)
 dv={}
 for role in ('pool','single'):
  up,base=(aps[f'{role}:{n}'] for n in ('K','F0'))
  z=up-base
  # Exactly 364 leave-one-scene rows; subsequent block indexes are descriptive strata.
  dv[role]=ref.delta_summary(z[:,:606+364])
  dv[role].update({k:dict(point=z[0,i].tolist(),ci95=np.quantile(z[0,i+1:i+601],[.025,.975],axis=0).T.tolist(),
                           images=int(masks[k].sum()),scenes=len({grp[n] for n,a in zip(names,masks[k]) if a})) for k,i in chosen.items()})
 strict=ref.STRICT
 cov={}
 for role,st in per.items():
  cov[role]={k:b.classify_stages(p,gt,names) for k,p in st.items() if k!='wbf' or role=='K'}
 for role in ('R0','D'):
  cov[role]=b.classify_stages({n:ref.only(bank[role][n]) for n in names},gt,names)
 ledger={};strict_report={}
 for t in strict:
  a=formal['pool:K']['winner'][t];p=formal['pool:F0']['winner'][t]
  new=set(a)-set(p);lost=set(p)-set(a); eligible=cov['K']['pre'][t]-(cov['F0']['pre'][t]|cov['R0'][t]|cov['D'][t])
  unique=new&eligible
  source_proven=0
  for n,j in unique:
   target=gt[n][j]
   if any(ids[0][0]=='K' and bb.category==target.category and ref.iou(bb.xyxy,target.xyxy)>=t
          for bb,ids in origin[n][a[n,j]]):source_proven+=1
  ledger[str(t)]=dict(gain=sorted(new),loss=sorted(lost),raw_independent=sorted(eligible),independent_win=sorted(unique))
  strict_report[str(t)]=dict(prior=len(p),enhanced=len(a),gain=len(new),loss=len(lost),loss_rate=(len(lost)/len(p) if p else None),
        pooled_from_new_raw=len(unique),pooled_with_qualifying_crop=source_proven,scenes=len({grp[n] for n,_ in unique}),
        new_pre_independent=len(eligible),new_pre_no_gain=len(eligible-unique),
        single_REF=len(formal['single:F0']['winner'][t]),single_K=len(formal['single:K']['winner'][t]),
        availability={f'{x}:{k}':len(z[t]) for x in ('F0','K') for k,z in cov[x].items()})
 dp=dv['pool'];x=dp['point']
 checks=dict(point=x[0]>=.10,ci=dp['ci95'][0][0]>0,folds=sum(v>0 for v in dp['folds'][0])>=4,
             AP50=x[1]>=-.10,strict_sum=x[9]+x[10]>=0,
             damage=all(strict_report[t]['loss_rate'] is not None and strict_report[t]['loss_rate']<=.05 for t in ('0.9','0.95')))
 report=dict(decision='MATURE_CONFIRMED_PROPOSAL_ONLY' if all(checks.values()) else 'STOP',gates=checks,
       metrics={k:v['metrics'] for k,v in formal.items()},comparisons=dv,strict=strict_report,
       historical_reference_exact_rows=60000,coverage=dict(images=600,routed=fo['actual_roi_forwards']),
       scope='H600 locked; no fitting or production; predeclared scene slices descriptive only')
 for role,dct in (('pool:F0',old),('pool:K',main),('single:F0',olds),('single:K',sing)):
  if role=='pool:F0': formal_out={}
  formal_out[role]={n:[s.row(x) for x in rr] for n,rr in dct.items()}
 write(JOB/'formal.json.gz',formal_out)
 write(JOB/'ledger.json.gz',dict(strict=ledger,
        membership={'F0':{n:[[t[0] for _,t in row] for row in q] for n,q in old_origin.items()},
                    'K':{n:[[t[0] for _,t in row] for row in q] for n,q in origin.items()}},
        matches={k:{str(t):[[n,j,i] for (n,j),i in v.items()] for t,v in z['winner'].items()} for k,z in formal.items()}))
 np.savez(JOB/'ap_arrays.npz',**aps)
 write(JOB/'report.json',report)
 print('DECISION',report['decision'],checks,flush=True)


if __name__=='__main__': {'prepare':prepare,'score':run}[sys.argv[1]]()
