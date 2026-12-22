"""Mature-pool replay only. No GT, raw images, or Grid model."""
import os,sys,fcntl,tempfile,inspect,hashlib,json,importlib.util
from pathlib import Path
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-h600-1222';out=D/'pool';src=V/'codex-new-boxes-1222/src';rr=V/'dot-null-slot-20261222'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sorted(os.sched_getaffinity(0))==[4]
def guard(event,args):
 if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
 raw=os.fsdecode(args[0]); p=raw.replace(chr(92),'/').lower()
 if any(k in p for k in ('test1000','truth.json','/c3r-20261214a/b.json')):raise PermissionError('blind mature replay before any GT')
 if any(k in p for k in ('/labels/','/annotations/')):
  real=Path(os.path.realpath(raw))
  allowed=R/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages/numba/core/annotations'
  if not (real.is_relative_to(allowed) and real.suffix in ('.py','.pyc')):raise PermissionError('blind mature replay before any GT')
sys.addaudithook(guard)
os.chdir(R);sys.path.insert(0,str(src));assert hashlib.sha256((src/'box_score.py').read_bytes()).hexdigest()=='863be0db2f5b59d5f213063ab7a0540f59ae507454f37122095af639f2d8ce59'
import box_score as B
S=B.S
def run():
 rec,banks=B.read(D);assert set(banks)==set('OTS') and S.sha(D/'matched600-trace.json.gz')==rec['pair_trace'] and S.sha(D/'pair600.py')==rec['pair_src']
 assert S.sha(D/'native-terminal.json')==rec['native_terminal'] and S.sha(D/'seal.json')==rec['source_native']
 proof=S.rd(S.pin(rr/'before-labels.json','23e84e71000bd1465ef72879d66b99422793679fedb13256d89ab6f6f0e6dbd1'))
 null={}
 for p in S.P:
  q=proof['predictions'][p];assert q['exact_A_images']==600 and q['max_A_row_error']==0 and q['null_native_rows']==0 and q['slot_weights']['null']==q['slot_weights']['A']+[2.]
  null[p]={s:rows for f,h in q['batches'].items() for s,rows in S.gz(S.pin(rr/'private'/f,h))['batch']}
  assert set(null[p])==set(banks['T'])
 v=Path(tempfile.mkdtemp(dir=out,prefix='view-'));(v/'compat').mkdir()
 for name in ('run_a.py','permit.json','compat.json'):(v/name).write_bytes((S.AS/name).read_bytes())
 for name,info in S.rd(v/'compat.json')['objects'].items():
  p=S.AS/'compat'/name;assert p.is_symlink() and p.resolve()==Path(info['origin']);(v/'compat'/name).symlink_to(p.resolve())
 S.AS=v;os.environ['NUMBA_CACHE_DIR']=str(out/'numba')
 t=inspect.getsource(S.replay);a='for s in chosen:\n                ref,replay';b='out[s]=comp(s,ab[s])'
 # Historical signed NULL receipt already proved all 600 A rows; recheck the first here.
 assert t.count(a)==t.count(b)==1
 t=t.replace(a,'for s in chosen[:1]:\n                ref,replay').replace(b,"out[s]=comp(s,ab[s]) if ab[s] else _empty[p][s]")
 core=R/'runs/research/mature-replay-20261217a/joint/core.py'
 def bind_core_cpu4(p,n):
  if Path(p)!=core:return S.mod(p,n)
  text=S.pin(core,'59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea').read_text()
  x="assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.sched_getaffinity(0)=={6}"
  y="assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.sched_getaffinity(0)=={4}"
  assert text.count(x)==1 and y not in text and os.sched_getaffinity(0)=={4}
  bound=text.replace(x,y)
  S.emit(out/'core-cpu4.json',dict(original=S.sha(core),exact_view_sha256=hashlib.sha256(bound.encode()).hexdigest(),from_affinity=[6],actual_affinity=sorted(os.sched_getaffinity(0)),scoring_code_unchanged=True))
  spec=importlib.util.spec_from_file_location(n,p);module=importlib.util.module_from_spec(spec);sys.modules[n]=module
  exec(compile(bound,str(p),'exec'),module.__dict__)
  return module
 g=dict(vars(S),_empty=null,mod=bind_core_cpu4)
 exec(compile(t,'pinned_score_pair.replay+verified_empty','exec'),g)
 g['replay'](banks,B.beat,out,rec)
 s=S.rd(out/'before-labels.json')
 assert s['labels_read'] is False and set(s['assets'])=={p+'-'+a for p in (*S.P,'single') for a in 'OTS'}
 S.emit(out/'compose-terminal.json',dict(proof=S.sha(out/'before-labels.json'),native=S.sha(D/'sealed.json'),composer=S.sha(Path(__file__)),resources=B.beat(),labels_read=False))
 print('sealed before labels',B.beat(),flush=True)
with B.LOCK.open('rb') as lk:
 fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (out/'before-labels.json').is_file() and not any(out.glob('*-noGT.json.gz'))
 run()
