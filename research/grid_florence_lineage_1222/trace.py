"""Selective mature lineage only, no scoring; compare each recreated final with saved rows."""
from pathlib import Path
import os,sys,json,hashlib,ast,tempfile,importlib.util,time,resource,warnings,fcntl,collections
H=Path.home();ROOT=H/'projects/mmd';X=ROOT/'runs/research';V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-florence-lineage-1222'
G=V/'astra-grid-h600-1222';F=V/'dot-florence-native-1222';J=X/'dot62-v8-initpair-20261221a';hist=X/'dot62-h600-proof-20261221a/attribution.py'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python') and os.sched_getaffinity(0)=={2}
os.chdir(ROOT);sys.path[:0]=[str(J),str(ROOT)]
hashes=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert hashes(J/'score_pair.py')=='6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f'
import score_pair as S
def env():
 src=S.AS;v=Path(tempfile.mkdtemp(dir=D,prefix='compat-'));(v/'compat').mkdir()
 for n in ('run_a.py','permit.json','compat.json'):(v/n).write_bytes((src/n).read_bytes())
 for n,info in S.rd(v/'compat.json')['objects'].items():
  p=src/'compat'/n;assert p.is_symlink() and p.resolve()==Path(info['origin']);(v/'compat'/n).symlink_to(p.resolve())
 m=S.mod(S.pin(v/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'grid_florence_exact_A')
 m.select_overlay(S.rd(S.pin(v/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449')))
 for p,h in m.SOURCE_PINS.items():S.pin(p,h)
 dep=m.CORE;text=dep.read_text()
 a="assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.sched_getaffinity(0)=={6}";b=a.replace('{6}','{2}')
 assert text.count(a)==1 and b not in text and os.sched_getaffinity(0)=={2}
 t=text.replace(a,b);sp=importlib.util.spec_from_file_location('lineage_exact_original_core_cpu2',dep);O=importlib.util.module_from_spec(sp);sys.modules[sp.name]=O;exec(compile(t,str(dep),'exec'),O.__dict__)
 sys.path[:0]=[str(ROOT),str(m.LB)]
 L=S.mod(m.LB/'e6_mature_replay.py','lineage_l6');B=S.mod(m.LB/'lb_frozen_mature_replay.py','lineage_lb')
 l,_=L.bank(O);b=B.swb(O);ix=O.labels.index('C3')
 raw=S.gz(S.pin(m.H2/'h600/native.json.gz',m.SOURCE_PINS[m.H2/'h600/native.json.gz']))
 h2=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in O.stems})
 h2={s:O.nms([y for y in x if y.confidence>=.001],.7) for s,x in h2.items()}
 return O,B,l,b,ix,h2,hashes(dep),hashlib.sha256(t.encode()).hexdigest()
def stage_funcs(np):
 src=S.pin(hist,'a9fc9e00fff48dda5a83ae17d8fcfb0f7da61861513efe5912ce0d5ae578f556').read_text();A=ast.parse(src)
 names=('brief','fp','stage','equal')
 a=ast.Module(body=[n for n in A.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
 assert len(a.body)==len(names);g={'collections':collections,'replace':__import__('dataclasses').replace,'np':np,'need':S.need};exec(compile(a,str(hist),'exec'),g)
 return g['stage'],g['equal'],g['brief']
def run():
 start=time.monotonic();cpu=time.process_time();os.environ['NUMBA_CACHE_DIR']=str(D/'numba')
 warnings.filterwarnings('ignore',message='Zero area box skipped:.*');O,B,l,b,ix,h2,pin0,pin2=env()
 # Numpy can load only after the exact archived overlay.
 import numpy as np
 import e05_competition_eval as E,census as C
 from freeze import sha,load,save
 from e06_inference_eval import PRIMARY
 se=load(D/'census.json');assert sha(D/'census.py')==se['source']
 cohort=load(S.pin(D/'trace-roster.private.json.gz',se['trace_roster']))
 stage,equal,brief=stage_funcs(np);ok={}
 g=S.rd(S.pin(G/'pool/before-labels.json','c4091ed9d52b838c925d7bf88a24291483726002f8611315b3a7ba5c5d9092e8'))
 f=S.rd(S.pin(F/'score/before-labels.json','c6f6404c14edd4bab6a0ba1d1567a3e91f11a4b74f06f180da6c9c51f9397a4b'))
 assert g['labels_read'] is False and f['labels_read'] is False and len(O.stems)==600
 streams={k:O.E.unpack(z) for k,z in C.banks.items()}
 def prior(n):
  r=[v[n] for _,v,_ in O.streams]+[l[n],b[n]];r[ix]=h2[n];return r
 def item(st,j,q,th,win):
  ret={'candidate_input_iou':E.iou(st['source'][j].xyxy,q.xyxy)}
  if ret['candidate_input_iou']<th:ret['candidate_below_original_threshold']=True
  v=st['source'][j];clipped=tuple(np.clip(v.xyxy,0.,1.));ret['clipped_iou']=E.iou(clipped,q.xyxy);ret['source_score']=v.confidence
  if v.confidence<float(PRIMARY):ret['phase']='source_floor';return ret
  if clipped[0]>=clipped[2] or clipped[1]>=clipped[3]:ret['phase']='source_invalid_after_clip';return ret
  z=st['lookup'].get((27,j),set())
  if len(z)!=1:ret['phase']='unknown_ambiguous_membership';return ret
  a=next(iter(z));m=st['members'][a]
  if any(k==27 and j in ids and len(ids)!=1 for k,ids in m):ret['phase']='unknown_duplicate_signature';return ret
  ret['cluster_member_count']=len(m);ret['cluster_identity']=a;ret['cluster_historical_member_count']=sum(k!=27 for k,jj in m)
  v=st['fused'][a];ret['wbf_iou']=E.iou(v.xyxy,q.xyxy);ret['wbf_score']=v.confidence
  u=st['pool_for_cluster'].get(a)
  # A qualifying bound might be rescued after input clip and WBF; use the genuine downstream eligibility.
  if v.category!=q.category:ret['phase']='unknown_class_not_preserved';return ret
  if ret['wbf_iou']<th:
   ret['phase']='clipped_and_wbf_below_target' if ret['clipped_iou']<th else 'wbf_geometry_lost'
   return ret
  if u is None:
   if not E.valid_box(v):ret['phase']='wbf_box_invalid'
   elif v.confidence<=O.CUTOFF:ret['phase']='wbf_score_floor'
   elif id(v) not in st['eligible200']:ret['phase']='pre200_exclusion'
   elif any(h.category==v.category and h.xywh==v.xywh for h in st['pool']):ret['phase']='same_geometry_pool_dedup'
   else:ret['phase']='unknown_pool_membership'
   return ret
  v=st['ranked'][u];ret['before_credit_rank']=u+1;ret['post_credit_rank']=st['order'][id(v)]+1;ret['credit']=float(st['util'][u]);ret['post_credit_score']=float(v.confidence)
  j=st['aft_id'].get(id(v));f=st['final_id'].get(id(v));ret['nms_index']=j;ret['final_index']=f
  if j is None:ret['phase']='nms90_exclusion'
  elif f is None:ret['phase']='post_credit_score_floor' if v.confidence<=O.CUTOFF else 'top100_exclusion'
  elif f!=win:ret['phase']='final_geometry_without_same_gt_match'
  else:ret['phase']='actual_same_gt_tp'
  return ret
 hit={}
 for t in cohort.values():
  for x in t:hit.setdefault((x['p'],x['alg'],x['s']),[]).append(x)
 out=[]
 for pool in C.P:
  O.switch(pool)
  with B.append(O,np,3):
   assert len(O.ww)==28 and O.ww[-1]==2 and abs(O.ww.sum()-(48.5 if pool=='P13E2' else 44.5))<1e-12
   for alg in ('Grid','Florence'):
    r0={s:z for (p,a,s),z in hit.items() if p==pool and a==alg}
    cols='TO' if alg=='Grid' else 'T';banks={}
    for arm in cols:
     k=pool+'-'+arm
     banks[arm]=S.gz(S.pin((G/'pool' if alg=='Grid' else F/'score')/(k+'-noGT.json.gz'),g['assets'][k] if alg=='Grid' else f['files'][k+'-noGT.json.gz']))
    for s,ev in r0.items():
     st={};fail={}
     for arm in cols:
      rr=prior(s)+[streams[alg,arm][s]]
      try:
       t=stage(O,rr,s)
       parity=equal([brief(v) for v in t['final']],banks[arm][s])
       ok[pool+'|'+alg+'|'+arm+'|'+s]=bool(parity)
       if not parity:fail[arm]='unknown_final_row_parity';continue
       t['source']=rr[-1];t['eligible200']={id(v) for v in sorted([v for v in t['fused'] if E.valid_box(v) and v.confidence>O.CUTOFF],key=lambda v:-v.confidence)[:200]};st[arm]=t
      except (ValueError,AssertionError,RuntimeError) as e:
       ok[pool+'|'+alg+'|'+arm+'|'+s]=False
       fail[arm]='unknown_instrumentation_'+type(e).__name__
     for x in ev:
      rr=C.L[x['gidx']];assert rr['i']==x['gt'] and rr['s']==s and rr['c']==E.CLASSES[x['c']]
      q=E.Box(x['c'],tuple(rr['bbox']));th=x['tau'];j=x['input_row'];d=dict(x)
      for arm in cols:
       d[arm]=item(st[arm],j,q,th,x['wins'][alg+arm]) if arm in st else {'phase':fail[arm]}
       if arm=='T' and arm in st:assert abs(d[arm]['candidate_input_iou']-x['native_iou'])<1e-12
      out.append(d)
 assert len(out)==se['trace_native_row_x_gt_thresholds']
 save(D/'events.private.json.gz',out)
 save(D/'parity.private.json',ok)
 save(D/'trace-terminal.json',{'census_sha':sha(D/'census.json'),'events_sha':sha(D/'events.private.json.gz'),'parity_sha':sha(D/'parity.private.json'),'source':sha(Path(__file__)),'old_core':pin0,'cpu2_core':pin2,'rows':len(out),'parity_pass':sum(ok.values()),'parity_total':len(ok),'cpu_s':time.process_time()-cpu,'wall_s':time.monotonic()-start,'rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 print(load(D/'trace-terminal.json'),flush=True)
if __name__=='__main__':
 with (ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('rb') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
