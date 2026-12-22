"""Read immutable before-labels seal before reading any E05 annotation."""
import os,sys,fcntl,hashlib,json
from pathlib import Path
from collections import Counter
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-h600-1222';out=D/'pool';src=V/'codex-new-boxes-1222/src';rr=V/'dot-null-slot-20261222'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sorted(os.sched_getaffinity(0))==[4]
os.chdir(R);sys.path.insert(0,str(src));assert hashlib.sha256((src/'box_score.py').read_bytes()).hexdigest()=='863be0db2f5b59d5f213063ab7a0540f59ae507454f37122095af639f2d8ce59'
import box_score as B
S=B.S
def run():
 rec,banks=B.read(D);s=S.rd(out/'before-labels.json');term=S.rd(out/'compose-terminal.json')
 assert term['proof']==S.sha(out/'before-labels.json') and term['native']==S.sha(D/'sealed.json') and term['composer']==S.sha(D/'compose600.py')
 assert s['labels_read'] is False and s['export']==rec and s['A']==S.P and s['append_weight']==2 and set(s['assets'])=={p+'-'+a for p in (*S.P,'single') for a in 'OTS'}
 f={k:S.pin(out/(k+'-noGT.json.gz'),h) for k,h in s['assets'].items()}
 # Preserve all nine original identity checks before E05 opens the labels below.
 import numpy as np,e05_competition_eval as E
 assert hashlib.sha256((src/'audit.py').read_bytes()).hexdigest()=='5d53d07eda8c4fbc528e01393d7fb1c7d63bb5e5124c46a7ca0120efff0114a1'
 import audit
 outval,stems=B.reports(np,E,out,list(f),lambda k:f[k])
 _,st,g,_,_,novel=B.ground(np,E);assert st==stems
 ledger=audit.load_ledger(st,g);sc=np.array([z['sc'] for z in ledger]);cl=np.array([z['c'] for z in ledger]);nt=np.array([z['s'] in novel for z in ledger])[:,None];assert nt.sum()==925
 nh={k:np.concatenate([audit.coverage(g[n],b[n])[:,:,1] for n in st if g[n]]).astype(bool) for k,b in banks.items()}
 w={};strict={}
 def groups(z):
  return [dict(n=int(q.sum()),new145=int((q&nt[:,0]).sum()),scenes=len(set(sc[q])),by_class=dict(Counter(str(c) for c in cl[q]))) for q in z.T]
 result={'seal':S.sha(out/'before-labels.json'),'native':rec['arms'],'input_stats':rec['counts'],'by_iou':list(E.IOU_THRESHOLDS),'class_order':E.CLASSES,'gt':len(ledger),'novel_images':len(novel),'absolute':{k:B.stats(x) for k,x in outval.items()},'contrasts':{},'witness':{}}
 for p in S.P:
  h={'P13E2':'9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23','P2E2':'b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5'}[p]
  a=B.baseline(np,st,p+'-A');n=dict(np.load(S.pin(rr/'private'/(p+'-null-scores.npz'),h)));assert n['stems'].tolist()==st
  A={'A':a,'NULL':n,**{j:outval[p+'-'+j] for j in banks}};w[p]={j:x['winners']>=0 for j,x in A.items()}
  strict[p]=np.array([r[p]['any'] for r in ledger])[:,None]<np.array(E.IOU_THRESHOLDS)
  for k in ('A','NULL'):result['absolute'][p+'-'+k]=B.stats(A[k])
  result['contrasts'][p]={};result['witness'][p]={}
  for k,b in [('T','O'),('T','S')]+[(k,b) for k in banks for b in ('A','NULL')]:
   result['contrasts'][p][k+'-'+b]=B.contrast(np,A[b],A[k])
   gained=w[p][k]&~w[p][b];lost=w[p][b]&~w[p][k]
   result['witness'][p][k+'-'+b]={'gains':groups(gained),'lost':groups(lost),'strict_native_and_final':groups(gained&nh[k]&strict[p])}
 p,q=list(S.P);both={}
 for k,b in [('T','O'),('T','S')]+[(k,b) for k in banks for b in ('A','NULL')]:
  u=w[p][k]&w[q][k]&~w[p][b]&~w[q][b];v=~w[p][k]&~w[q][k]&w[p][b]&w[q][b]
  both[k+'-'+b]={'same_GT_gains':groups(u),'same_GT_losses':groups(v),'same_GT_strict_native_and_final':groups(u&nh[k]&strict[p]&strict[q])}
 result['both_pools']=both
 result['resources']=B.beat()
 S.emit(out/'RESULT.json',result)
 print('official complete',S.sha(out/'RESULT.json'),B.beat(),flush=True)
with B.LOCK.open('rb') as lk:
 fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (out/'RESULT.json').is_file()
 run()
