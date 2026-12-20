"""Offline H600 #231 exact lineage counterfactuals, no deployment/selection."""
import csv,sys,os,json,gzip,hashlib,collections,itertools
from pathlib import Path
import numpy as np
R=Path.cwd();X=R/'runs/research'; sys.path.insert(0,str(R))
import e05_competition_eval as E
OUT=Path(sys.argv[1]);assert os.environ['CUDA_VISIBLE_DEVICES']==''
OUT.mkdir(exist_ok=False)
D=X/'astra-e4-w-dual-backend-h600-sentinel-r2-20261220a'
fact=X/'astra-e4-factorial-s0-four-20261220a/w'
P=('P13E2','P2E2')
IOU=E.IOU_THRESHOLDS; TI=(0,5,8,9); HT=[IOU[t] for t in TI]
V=tuple(''.join(k for k,u in zip('GRS',bits) if u) for bits in itertools.product((0,1),repeat=3))
def h(f):
 q=hashlib.sha256()
 with open(f,'rb') as t:
  for b in iter(lambda:t.read(1<<20),b''):q.update(b)
 return q.hexdigest()
FILES={}
def pin(p,s):
 p=Path(p);a=h(p);assert a==s,(p,a,s);FILES[str(p.relative_to(R))]=a;return p
def rd(p):return json.loads(Path(p).read_bytes())
def gz(p):
 with gzip.open(p,'rt') as s:return json.load(s)
def pub(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def row(x):return E.Box(int(x[0]),tuple(x[1:5]),x[5] if len(x)>5 else 1.)
def toxy(x):
 if not x:return np.empty((0,4))
 q=np.asarray([b.xyxy for b in x],dtype='d');return q
def mat(g,b):
 a=toxy(g);p=toxy(b)
 overlap=np.maximum(0.,np.minimum(a[:,None,2:],p[None,:,2:])-np.maximum(a[:,None,:2],p[None,:,:2]))
 x=overlap[:,:,0]*overlap[:,:,1]
 u=np.prod(a[:,2:]-a[:,:2],axis=1)[:,None]+np.prod(p[:,2:]-p[:,:2],axis=1)[None,:]-x
 ok=np.asarray([q.category for q in g])[:,None]==np.asarray([q.category for q in b])[None,:]
 return np.divide(x,u,out=np.zeros_like(x),where=u>0.)*ok
def newacc():
 return dict(matches=[set() for _ in IOU],records=[[] for _ in range(12)])
def add(acc,stem,gt,boxes):
 boxes=E.top_predictions(boxes)
 if not boxes:return
 overlap=mat(gt,boxes)
 cand=np.argsort(-overlap,axis=0,kind='stable')
 used=np.zeros((len(IOU),len(gt)),bool)
 for j,q in enumerate(boxes):
  match=[]
  for t,thr in enumerate(IOU):
   records=cand[:,j]
   ids=records[(overlap[records,j]>=thr)&~used[t,records]]
   if len(ids):
    match.append(True);used[t,ids[0]]=True;acc['matches'][t].add((stem,int(ids[0])))
   else:match.append(False)
  acc['records'][q.category].append((q.confidence,match))
def score(acc,den):
 aa={}
 for c,rs in enumerate(acc['records']):
  marr=list(zip(*(x for _,x in sorted(rs,key=lambda z:-z[0])))) if rs else [()]*len(IOU)
  aa[c]=[E.ap101(m,den[c]) for m in marr]
 return E.summarize_ap(aa)
def bound(masks,cap):
 # One row family cannot serve two GTs. Distinct P and H are already permitted
 # simultaneously in historical bank; alternate geometries of P never create new row capacity.
 taken={}
 def augment(g,seen):
  for q in masks[g]:
   if q in seen:continue
   seen.add(q)
   if q not in taken or augment(taken[q],seen):taken[q]=g;return True
  return False
 for g in sorted(range(len(masks)),key=lambda i:len(masks[i])):
  if len(taken)==cap:break
  augment(g,set())
 return len(taken)
def main():
 pin(R/'e05_competition_eval.py','22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2')
 seal=rd(pin(D/'predictions-before-labels.json','0de9f508144759b39caf1a93edf1be2bc69b62d6162f10a095dbacfb56065187'))
 science=rd(pin(D/'science.json','adb494b2dec8befffc3ba11e2ecd1f170931dca8d74a1654e17bdfd902e6bca9'))
 e4seal=rd(pin(fact/'predictions-seal.json','f10c05f6b317fe40dacf26c071da12da0b352557112e2d6138de6728c767b310'))
 assert seal['no_labels'] and e4seal['no_labels']
 def src(q):
  rec=seal['stages'][q];return gz(pin(rec['path'],rec['sha256']))
 # All replay inputs, including explicit per-frame P/H IDs, are pinned to the
 # actual prelabel receipts before H600 labels are read.
 allrows={}
 for p in P:
  for a,orig in [('REF',None),('E4_W','W')]:
   k=p+'/'+a
   li=seal['lineage'][k];line=gz(pin(li['path'],li['sha256']))
   final=src(k+'/TXT8_FINAL');primary=src(k+'/TXT8_PRIMARY');sam=src(k+'/SAM33')
   if a=='REF':
    f=X/'astra-codetr-l6-b10-append-dual-20261218a/ledger'/f'{p}-LB.json.gz'
    s={'P13E2':'f52e7eb6bec753ded463aac6bbc1779eb00c68fc16c48fe76c436fab5572e6d6','P2E2':'347d59a8ff459ea85279c3fbcf89ac8773d344006125120080ea180c64203b5b'}[p]
    native=gz(pin(f,s))
   else:
    native=gz(pin(fact/f'{p}-noGT.json.gz',e4seal['pools'][p]['predictions']))[orig]
   assert list(final)==list(primary)==list(native)==list(sam)==list(line) and len(final)==600,k
   allrows[k]=(final,primary,sam,native,line)
 pub(OUT/'asset-pins-before-H600-truth.json',dict(authority='verified study approval (identifier redacted)',assets=FILES,uses_Txt8_RoundTrip_output=True))
 truth=gz(pin(R/'runs/val/mmd-r9b/joint-v1/truth.json.gz','3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'))['truth']
 den=collections.Counter(int(x[0]) for rs in truth.values() for x in rs)
 ans={}
 for key,(fin,pri,sam,native,line) in allrows.items():
  print('START',key,flush=True)
  acc={v:newacc() for v in V}; bnd=np.zeros(len(HT),dtype=int); fixed_bnd=np.zeros(len(HT),dtype=int)
  gs_rows=S_rows=R_rows=0
  for stem,last0 in fin.items():
   g=[row(x) for x in truth[stem]]
   l=line[stem]; ids0=l['stages']['TXT8_FINAL']; ids1=[('P',q) for q in l['stages']['TXT8_PRIMARY']]
   last=list(map(row,last0)); primary=list(map(row,pri[stem])); before=list(map(row,native[stem]));assert len(last)==len(ids0) and len(primary)==len(ids1) and len(last)<=100 and len(primary)<=100
   for kind,idx in ids0:
    assert kind in ('P','H') and 0<=idx<len(before)
   oldids=set(map(tuple,ids0)); newids=set(map(tuple,ids1))
   S_rows+=len(newids-oldids)
   for (kind,j),q in zip(ids0,last):
    if kind=='P':
     assert q.category==before[j].category
     gs_rows+=q.xywh!=before[j].xywh;R_rows+=q.confidence!=before[j].confidence
   for v in V:
    seq,ids=(primary,ids1) if 'S' in v else (last,ids0)
    if v:
     seq=[E.Box(q.category,(before[j].xywh if 'G' in v else q.xywh),
              before[j].confidence if 'R' in v else q.confidence) if t=='P' else q
          for q,(t,j) in zip(seq,ids)]
    add(acc[v],stem,g,seq)
   # Label-only matching upper bound, full historical frozen valid primary-identity
   # alternatives plus observed retained H geometries. Same max 100, no invented boxes.
   b=[]; bi=[]
   for typ,rows,ids in [('final',last,ids0),('primary',primary,ids1),('sam',list(map(row,sam[stem])),[('P',j) for j in l['stages']['SAM33']]),('native',before,[('P',j) for j in range(len(before))])]:
    b+=rows;bi.extend(tuple(x) for x in ids)
   ov=mat(g,b); exact=mat(g,last)
   for i,t in enumerate(HT):
    bnd[i]+=bound([set(bi[j] for j in np.flatnonzero(a>=t)) for a in ov],100)
    fixed_bnd[i]+=bound([set(np.flatnonzero(a>=t)) for a in exact],100)
  metrics={v:score(a,den) for v,a in acc.items()};m0=metrics['']['mAP50-95']*100
  # Independent exact official scorer parity before promoting this analysis.
  gx={s:list(map(row,truth[s])) for s in fin};px={s:list(map(row,fin[s])) for s in fin}
  match_baseline=E.score_competition(gx,px)
  assert abs(match_baseline['mAP50-95']*100-m0)<1e-9,(key,m0,match_baseline['mAP50-95'])
  point={v:dict(map_pct=m['mAP50-95']*100,delta_pp=m['mAP50-95']*100-m0,hit=[],won=[],lost=[]) for v,m in metrics.items()}
  ovs=[]
  for i,t in enumerate(TI):
   ref=acc['']['matches'][t]
   gained={v:acc[v]['matches'][t]-ref for v in V}
   for v,a in acc.items():
    point[v]['hit'].append(len(a['matches'][t]));point[v]['won'].append(len(gained[v]));point[v]['lost'].append(len(ref-a['matches'][t]))
   union=set.union(*(gained[v] for v in 'GRS'));joint=gained['GRS']
   ovs.append(dict(iou=IOU[t],intersection_GR=len(gained['G']&gained['R']),intersection_GS=len(gained['G']&gained['S']),
       intersection_RS=len(gained['R']&gained['S']),intersection_GRS=len(gained['G']&gained['R']&gained['S']),
       singles_union=len(union),joint_new=len(joint),joint_only_vs_singles_union=len(joint-union),singles_absent_joint=len(union-joint),
       exact_final_membership_oracle_extra=int(fixed_bnd[i])-len(ref),frozen_geometry_membership_oracle_extra=int(bnd[i])-len(ref)))
  ans[key]=dict(rows_changed_original_G=int(gs_rows),rows_changed_original_R=int(R_rows),
      returned_primary_seats=int(S_rows),applicable_axes='actual exact P/HS lineage, G/R are retrospective fixed policy, not label-tuned',
      official_crosscheck=True,results=point,overlap=ovs)
  pub(OUT/(key.replace('/','-')+'.json'),ans[key])
  print('DONE',key,{v:round(z['delta_pp'],6) for v,z in point.items()},flush=True)
 pub(OUT/'complete.json',dict(outcome='H600_COUNTERFACTUAL_NOT_DEPLOYMENT',truth='H600 only',scoring_IoU=list(HT),assets=FILES,banks=ans))
 with (OUT/'variants.csv').open('x') as f:
  w=csv.writer(f);w.writerow(['bank','variant','mAP_pct','delta_pp']+[f'{k}_{t}' for k in ('hit','won','lost') for t in HT])
  for bank,rec in ans.items():
   for tag,t in rec['results'].items():w.writerow([bank,tag or 'FINAL',t['map_pct'],t['delta_pp'],*t['hit'],*t['won'],*t['lost']])
 with (OUT/'axes-overlap.csv').open('x') as f:
  cols=list(next(iter(ans.values()))['overlap'][0])
  w=csv.DictWriter(f,fieldnames=['bank']+cols);w.writeheader()
  for bank,t in ans.items():
   for rr in t['overlap']:w.writerow(dict(bank=bank,**rr))
if __name__=='__main__':main()
