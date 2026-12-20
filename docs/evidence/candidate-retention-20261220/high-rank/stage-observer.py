"""Fixed 42 observed losses, actual frozen Top300 stock/P2 E40+A, no GPU or mutations."""
import csv,collections,fcntl,os,sys,math,json,gzip,hashlib,time,resource
from pathlib import Path
from dataclasses import replace
R=Path.cwd(); X=R/'runs/research'
sys.path.insert(0,str(X/'astra-round6-p1-cpu-20261220a/source'))
import p1_cpu as P
Y=X/'astra-round7-yolo26m-p2-stock-e40-20261220a'
M=X/'astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a'
OLD=X/'astra-r7-yolo26m-retention-winner-diagnostic-20261220a'
OFILE=OLD/'mature_winner_changes_iou075.csv'
START=time.monotonic()
PINS={}
def pin(q,h):
 q=P.pin(q,h); PINS[str(q.relative_to(R))]=h;return q
def psc(s):return P.gzread(s)
def vals(a):return P.box_values(a)
def corners(q):return tuple(min(max(float(x),0.),1.) for x in q.xyxy)
def brief(row,mapping,n=25):
 k=mapping.get(id(row),{})
 ans=dict(row=vals(row),kind=k.get('kind'),cluster=k.get('cluster'),members_count=len(k.get('members',())))
 if 'members' in k:ans['members']=k['members'][:n]
 return ans
def trace(C,np,per,s):
 def kb(row,w):
  return int(row.category),float(row.confidence)*float(w),*corners(row)
 ids={}
 for i,rows in enumerate(per):
  for j,b in enumerate(rows):ids.setdefault((i,kb(b,C.ww[i])),[]).append((i,j))
 treat,clusters=C.trace(per,.75)
 lm={}
 for i,(q,ms) in enumerate(zip(treat,clusters)):
  anchors=[]
  for r in ms:
   k=(int(r[3]),(int(r[0]),float(r[1]),*map(float,r[4:])))
   assert k in ids, ('member mapping mismatch',k)
   anchors+=ids[k]
  lm[id(q)]={'kind':'WBF','cluster':i,'members':anchors}
 fusedplus=treat+list(C.c4[s])+list(C.best[s])
 pool,kind=C.make_pool(treat,C.c4[s],C.best[s],sum(C.ww),C.cfg['best_weight'])
 for j,(q,k) in enumerate(zip(pool,kind)):
  if int(k)==0:assert id(q) in lm
  else:lm[id(q)]={'kind':'C4_detached' if int(k)==1 else 'Best_detached','cluster':None,'members':[]}
 for q in C.c4[s]:lm[id(q)]={'kind':'C4_detached','cluster':None,'members':[]}
 for q in C.best[s]:lm[id(q)]={'kind':'Best_detached','cluster':None,'members':[]}
 utility=np.clip(C.heads[C.fold[s]].predict(C.pool_features(pool,per[C.ix['R6']],per[C.ix['R7']],kind,'TransferExpanded')),.001,1.)
 credited=[replace(b,confidence=float(np.sqrt(b.confidence*u))) for b,u in zip(pool,utility)]
 ordered_pre={id(q):j+1 for j,q in enumerate(sorted(pool,key=lambda a:-a.confidence))}
 ordered_post={id(q):j+1 for j,q in enumerate(sorted(credited,key=lambda a:-a.confidence))}
 for i,(a,b,u) in enumerate(zip(pool,credited,utility)):
  lm[id(b)]={**lm[id(a)],'pre_credit_score':a.confidence,'realcredit':float(u),
             'rank_before_realcredit':ordered_pre[id(a)],'rank_after_realcredit':ordered_post[id(b)]}
 nms=C.nms(credited,.90)
 cutoff=[b for b in nms if b.confidence>C.CUTOFF]
 final=C.submit(nms,0)
 return dict(stages=[('WBF75_OR_ORIGINAL_C4_BEST',fusedplus),('PRE200_AFTER_DEDUP',pool),
                    ('REALCREDIT',credited),('NMS90',nms),('CUTOFF',cutoff),('TOP100',final)],
             raw_wbf=treat,final=final,source=lm)

def analyze(E,report,base,treat,truth,arm_sources,pool,source_names):
 gt=truth[int(report['gt_index'])]
 g=row=lambda a: E.Box(int(a[0]),tuple(a[1:5]))
 gt=g(gt)
 oldrow=base['final'][int(report['a_stored_ordinal'])-1]
 assert abs(E.iou(gt.xyxy,oldrow.xyxy)-float(report['a_iou']))<1e-12 and abs(oldrow.confidence-float(report['a_score']))<1e-14
 assert oldrow.category==gt.category
 threshold=.75
 def best(seq):return max(((E.iou(q.xyxy,gt.xyxy),q) for q in seq if q.category==gt.category),key=lambda a:a[0],default=(0.,None))
 def passing(seq):return [(E.iou(q.xyxy,gt.xyxy),q) for q in seq if q.category==gt.category and E.iou(q.xyxy,gt.xyxy)>=threshold]
 stages=[]
 tc=treat['source'];oldinfo=base['source'][id(oldrow)]
 original=set(map(tuple,oldinfo.get('members',())))
 matched=[]
 if original:
  for q in treat['raw_wbf']:
   z=tc[id(q)]; members=set(map(tuple,z['members'])); common=original&members
   if common:matched.append(dict(covered_original_members=len(common),original_members=len(original),cluster_members=len(members),
          YOLO_members=sum(x[0]==27 for x in members),iou=E.iou(q.xyxy,gt.xyxy),**brief(q,tc)))
  matched.sort(key=lambda r:(-r['covered_original_members'],-r['iou']))
 raw_pool=passing(arm_sources)
 for name,rr in treat['stages']:
  mx,w=best(rr); qual=passing(rr)
  stages.append(dict(stage=name,same_class_qualifying=len(qual),max_same_class_iou=mx,
    best=None if w is None else dict(iou=mx,**brief(w,tc,8)),
    qualifying=[dict(iou=x,**brief(v,tc,8)) for x,v in qual[:12]]))
 # No box geometry is altered from pre200 onward, so the first missing
 # class-correct geometric candidate diagnoses stage; never map loss from source Top100.
 pass_seq=[x['same_class_qualifying']>0 for x in stages]
 assert not pass_seq[-1] and all(a>=b for a,b in zip(pass_seq,pass_seq[1:])),(report['stem'],pass_seq)
 if not pass_seq[0]:
  reason='WBF_GEOMETRY_OR_CLUSTER_NO_QUALIFYING_ROW'
 elif not pass_seq[1]:reason='WBF_KEEP_PRE200_DEDUP_OR_PRE_CUTOFF'
 elif not pass_seq[2]:reason='UNOBSERVABLE_REALCREDIT_GEOMETRY_CONTRADICTION'
 elif not pass_seq[3]:reason='NMS90_GEOMETRY_STILL_VALID_BEFORE_SUPPRESSION'
 elif not pass_seq[4]:reason='CONFIDENCE_FLOOR_AFTER_REALCREDIT_NMS'
 elif not pass_seq[5]:reason='TOP100_RANK_NO_SEAT_GEOMETRY_STILL_VALID'
 else:reason='UNOBSERVABLE_E05_GREEDY'
 # Gated stronger claim: one unique linked treatment WBF cluster still
 # contains all elected old members, so the numerical change is attributable
 # to measured WBF composition/mean, not merely absent context.
 linked=matched[0] if len(matched)==1 and matched[0]['covered_original_members']==len(original) else None
 detail='UNOBSERVABLE_OLD_ROW_CLUSTER_LINK'
 if linked is not None:
  detail='EXACT_ALL_OLD_MEMBERS_IN_ONE_TREATMENT_CLUSTER'
  if reason.startswith('WBF_GEOMETRY') and linked['iou']<.75:
   detail='EXACT_ALL_OLD_MEMBERS_WBF_GEOMETRY_CROSSED_IOU75'
 if oldinfo['kind']!='WBF':detail='ORIGINAL_DETACHED_C4_OR_BEST_NO_WBF_ID'
 if reason.startswith('NMS90'):
  qual=passing(treat['stages'][2][1]); survivors=treat['stages'][3][1]
  suppression=[]
  for i,q in qual:
   r=next((v for v in survivors if v.category==q.category and E.iou(v.xyxy,q.xyxy)>.90 and v.confidence>=q.confidence),None)
   suppression.append(dict(lost_iou=i,lost=brief(q,tc),suppressing=None if r is None else {'pair_iou':E.iou(q.xyxy,r.xyxy),**brief(r,tc)}))
 else:suppression=[]
 return dict(pool=pool,arm=report['role'],stem=report['stem'],gt_index=int(report['gt_index']),gt_class=report['gt_class'],
             old_rank=int(report['a_score_rank']),old_iou=float(report['a_iou']),gt=[gt.category,*gt.xywh],
             old_box=brief(oldrow,base['source']),old_score_lineage=base['source'][id(oldrow)],
             full_native_Top300_source_rows=len(arm_sources),native_Top300_qualified=len(raw_pool),
             first_loss=reason,linked_geometry_certification=detail,all_linked_wbf_clusters=matched,
             stages=stages,suppression= suppression)

def run(out):
 assert os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6} and str(P.FUSION)==sys.executable
 P.pin(OFILE,'95399660f3a22e3d5bc65d82e479114a7c4c344eab57e747d1073123f43d308f')
 pin(OLD/'complete.json','a356f3600062d2132a1306b8c1b95f95b763515d00ffd85b34df050e49a80332')
 mature=P.jread(pin(M/'complete.json','2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311'))
 ms=P.jread(pin(M/'pre-label-seal.json','054a1ddb556bb7edaed9af6bf97df11f38cb563e7389a5d5dfdf0a267f757e71'))
 assert mature['pre_label_sha256']==PINS[str((M/'pre-label-seal.json').relative_to(R))] and ms['labels_read'] is False
 with OFILE.open() as f:targets=[r for r in csv.DictReader(f) if r['event']=='lost' and r['role'] in ('stock_e40','p2_e40')]
 counts=collections.Counter((r['pool'],r['role']) for r in targets)
 assert counts=={('P13E2','stock_e40'):11,('P13E2','p2_e40'):13,('P2E2','stock_e40'):5,('P2E2','p2_e40'):13}
 U=P.mod(pin(P.A_SOURCE,'3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'diag_current_frozen_A')
 for q,h in U.SOURCE_PINS.items():pin(q,h)
 os.environ['NUMBA_CACHE_DIR']=str(out/'numba');(out/'numba').mkdir()
 U.select_overlay({'compat_sha256':'d4860bbe7093a4466913e947c7474572c2a64b682e3b66a94dfd26575ef237c5'})
 sys.path[:0]=[str(R),str(U.LB)]
 import numpy as np
 import e05_competition_eval as E
 O=U.mod(U.CORE,'diag_current_core')
 EF=U.mod(U.LB/'e6_mature_replay.py','diag_frozen_l')
 BF=U.mod(U.LB/'lb_frozen_mature_replay.py','diag_frozen_b')
 ex=O.stems;idx=O.labels.index('C3')
 L,_=EF.bank(O);B=BF.swb(O)
 raw=psc(U.H2/'h600/native.json.gz');pull=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in ex})
 h2={s:O.nms([q for q in v if q.confidence>=.001],.7) for s,v in pull.items()};del raw,pull
 aseal=P.jread(pin(P.A/'label-free-seal.json','715fdfbff64b037214c6f8b1dda082f8f8d9377ad0b048d1e58a53c832880155'))
 banks={}
 for a,num in [('stock_e40',50490),('p2_e40',54962)]:
  c=ms['candidate_shas'][a]; root=Y/'h600'/a.split('_')[0]/'e40'
  receipt=P.jread(root/'receipt.json');sha=c[1]
  assert receipt['candidate_sha256']==sha and num==c[0]==receipt['candidate_count']
  assert receipt['epoch']==40 and receipt['arm']==a.split('_')[0]
  with gzip.open(pin(root/'candidates.jsonl.gz',sha),'rt') as f:x={Path(z['image']).stem:z['rows'] for z in map(json.loads,f)}
  assert set(x)==set(ex) and sum(map(len,x.values()))==num and all(len(q)<=300 for q in x.values())
  banks[a]=O.E.unpack(x)
 source_names=list(O.labels)+['L6native','B10','YOLO_E40_native_top300']
 traces={}
 for pool in P.POOLS:
  gold=psc(pin(P.A/f'{pool}-noGT.json.gz',aseal['bank_hashes'][pool]))
  O.switch(pool); w=O.ww.copy()
  for arm in banks:
   name=f'{pool}-{arm}-noGT.json.gz'
   old=psc(pin(M/name,ms['predictions'][name]))
   for target in [r for r in targets if (r['pool'],r['role'])==(pool,arm)]:
    s=target['stem']; k=(pool,arm,s)
    if k in traces:continue
    per=[v[s] for _,v,_ in O.streams]+[L[s],B[s]]
    per[idx]=h2[s]
    O.ww=np.r_[w,2.,2.]
    base=trace(O,np,per,s)
    assert list(map(U.bind_geometry,base['final']))==list(map(U.bind_raw,gold[s])),('A parity',pool,arm,s)
    O.ww=np.r_[w,2.,2.,2.]
    treatment=trace(O,np,per+[banks[arm][s]],s)
    assert list(map(U.bind_geometry,treatment['final']))==list(map(U.bind_raw,old[s])),('treatment parity',pool,arm,s)
    traces[k]=(base,treatment)
    O.ww=w
 P.publish(out/'replay-exact-before-labels.json',dict(assets=PINS,exact_pairs=[list(k) for k in traces],
      only_unchanged_scores=True,view='native original Top300 .001',weights='A+single original YOLO weight2',authority='verified research approval (identifier redacted)'))
 truth=psc(pin(R/'runs/val/mmd-r9b/joint-v1/truth.json.gz','3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'))['truth']
 findings=[]
 for q in targets:
  p,a,s=map(q.__getitem__,('pool','role','stem'))
  z=analyze(E,q,*traces[p,a,s],truth[s],banks[a][s],p,source_names)
  findings.append(z)
 def summary(p,a,high):
  x=[z for z in findings if (z['pool'],z['arm'])==(p,a) and (not high or z['old_rank']<=12)]
  return dict(n=len(x),old_ranks=sorted(z['old_rank'] for z in x),
     category_counts=dict(collections.Counter(z['first_loss'] for z in x)),
     full_old_member_geometry_crossed=sum(z['linked_geometry_certification']=='EXACT_ALL_OLD_MEMBERS_WBF_GEOMETRY_CROSSED_IOU75' for z in x))
 overall={f'{p}/{a}/{n}':summary(p,a,b) for p in P.POOLS for a in banks for n,b in [('all',False),('rank_le_12',True)]}
 P.publish(out/'complete.json',dict(outcome='EXACT_TOP300_MATURE_A_STAGED_LOSS_READ_ONLY',
    summary=overall,inputs=PINS,stage_src_names=source_names,GTs=findings,test1000=False,
    no_production_no_gpu=True,wall_s=time.monotonic()-START,
    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 with (out/'per-lost-gt.csv').open('x') as f:
  w=csv.writer(f);w.writerow(['pool','arm','stem','gt_index','class','rank','old_iou','Top300_rows','Top300_qualifying','first_loss','exact_link']+[v['stage']+'_maxIoU' for v in findings[0]['stages']])
  for z in findings:w.writerow([z[k] for k in ['pool','arm','stem','gt_index','gt_class','old_rank','old_iou','full_native_Top300_source_rows','native_Top300_qualified','first_loss','linked_geometry_certification']]+[v['max_same_class_iou'] for v in z['stages']])
 print(json.dumps(overall,ensure_ascii=False),flush=True)

if __name__=='__main__':
 out=Path(sys.argv[1]); assert not out.exists()
 with P.REPLAY_LOCK.open('r+b') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
  out.mkdir();run(out)
