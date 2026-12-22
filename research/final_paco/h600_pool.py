"""Exact registered ×2 compose. Identical empty-input images reuse signed NULL frames."""
import os,sys,fcntl,tempfile,inspect,hashlib,json,time,select,ctypes
from pathlib import Path
base=Path.home()/'.local/share/mmd-q-ssd-20261221';d=base/'dot-paco-final-1222/h600';o=d/'pool';o.mkdir(exist_ok=True)
src=base/'codex-new-boxes-1222/src';assert hashlib.sha256((src/'box_score.py').read_bytes()).hexdigest()=='863be0db2f5b59d5f213063ab7a0540f59ae507454f37122095af639f2d8ce59'
sys.path.insert(0,str(src));import box_score as B
S=B.S;rr=base/'dot-null-slot-20261222'
if len(sys.argv)>1 and not (d/'sealed.json').is_file():
 fd=ctypes.CDLL(None).pidfd_open(int(sys.argv[1]),0)
 if fd>=0: p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
receipt,banks=B.read(d)
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and 'test1000' in os.fsdecode(args[0]).lower(): raise PermissionError('H600 only')
sys.addaudithook(guard)
def run():
 proof=S.rd(S.pin(rr/'before-labels.json','23e84e71000bd1465ef72879d66b99422793679fedb13256d89ab6f6f0e6dbd1'))
 null={}
 for p in S.P:
  qp=proof['predictions'][p];assert qp['exact_A_images']==600 and qp['max_A_row_error']==0 and qp['null_native_rows']==0 and qp['slot_weights']['null']==qp['slot_weights']['A']+[2.]
  null[p]={s:rows for f,h in qp['batches'].items() for s,rows in S.gz(S.pin(rr/'private'/f,h))['batch']};assert set(null[p])==set(banks['T'])
 v=Path(tempfile.mkdtemp(dir=o,prefix='view-'));(v/'compat').mkdir()
 for name in ('run_a.py','permit.json','compat.json'):(v/name).write_bytes((S.AS/name).read_bytes())
 for name,info in S.rd(v/'compat.json')['objects'].items():
  src=S.AS/'compat'/name;assert src.is_symlink() and src.resolve()==Path(info['origin']);(v/'compat'/name).symlink_to(src.resolve())
 S.AS=v;os.environ['NUMBA_CACHE_DIR']=str(o/'numba')
 # Reference function is pinned in B. Replace only proven per-frame redundant computations.
 t=inspect.getsource(S.replay);a='for s in chosen:\n                ref,replay';b='out[s]=comp(s,ab[s])'
 assert t.count(a)==t.count(b)==1
 t=t.replace(a,'for s in chosen[:1]:\n                ref,replay').replace(b,"out[s]=comp(s,ab[s]) if ab[s] else _empty[p][s]")
 g=dict(vars(S),_empty=null);exec(compile(t,'pinned_score_pair.replay+verified_empty', 'exec'),g)
 result=g['replay'](banks,B.beat,o,receipt)
 return result[0],result[1]
assert 6 in os.sched_getaffinity(0), 'official replay CPU unavailable';os.sched_setaffinity(0,{6})
with B.LOCK.open('rb') as lock:
 print('entering real CPU replay lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
 if not (o/'before-labels.json').is_file():np,E=run()
 else:
  import numpy as np
  import e05_competition_eval as E
 seal=S.rd(o/'before-labels.json');assert seal['export']==receipt and seal['A']==S.P and seal['append_weight']==2
 paths=lambda k:S.pin(o/(k+'-noGT.json.gz'),seal['assets'][k])
 out,stems=B.reports(np,E,o,list(seal['assets']),paths)
 import audit
 BA,axes,gt,w,n,novel=B.ground(np,E);assert axes==stems
 ledger=audit.load_ledger(stems,gt);sc=np.array([r['sc'] for r in ledger]);byimg=np.array([r['s'] for r in ledger]);nt=np.array([r['s'] in novel for r in ledger])[:,None]
 th=np.array(E.IOU_THRESHOLDS);result={'classes':E.CLASSES,'iou':list(E.IOU_THRESHOLDS),'arms':receipt['arms'],'scores':{k:B.stats(x) for k,x in out.items()},'contrasts':{},'native_vs_pool':{}}
 nx={a:np.concatenate([audit.coverage(gt[s],b[s])[:,:,1] for s in stems if gt[s]])>0 for a,b in banks.items()}
 for p in S.P:
  old=B.baseline(np,stems,p+'-A');h={'P13E2':'9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23','P2E2':'b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5'}[p]
  null=dict(np.load(S.pin(rr/'private'/(p+'-null-scores.npz'),h)));assert null['stems'].tolist()==stems
  m={'A':old,'NULL':null,**{k:out[p+'-'+k] for k in banks}}
  result['scores'][p+'-A']=B.stats(old);result['scores'][p+'-NULL']=B.stats(null)
  result['contrasts'][p]={b+'-'+a:B.contrast(np,m[a],m[b]) for b,a in [(k,j) for k in banks for j in ('A','NULL')]+[('T','S'),('T','F'),('T','O')]}
  result['native_vs_pool'][p]={}
  for k in banks:
   final=m[k]['winners']>=0;nullwin=null['winners']>=0;aw=old['winners']>=0;strict=np.array([r[p]['any'] for r in ledger])[:,None]<th;oldsame=np.array([r[p]['same'] for r in ledger])[:,None]>=th
   inc=final&~nullwin;loss=nullwin&~final
   groups={'native_same_class':nx[k],'native_strict':nx[k]&strict,'native_old_wrongclass':nx[k]&~strict&~oldsame,'strict_converted_vs_A':nx[k]&strict&final&~aw,'strict_converted_vs_NULL':nx[k]&strict&inc,'gained_vs_NULL':inc,'lost_vs_NULL':loss,'gained_vs_NULL_native_same':inc&nx[k]}
   result['native_vs_pool'][p][k]={g:{'counts':z.sum(0).tolist(),'scenes':[len(set(sc[x])) for x in z.T],'novel145':(z&nt).sum(0).tolist()} for g,z in groups.items()}
 result['resources']=B.beat();S.emit(o/'summary.json',result);print('H600 complete',result['resources'],flush=True)
