"""One locked Clean1400 S0 replay, native C4 maturity or R47 actual/off8 only."""
from frozen import *
from collections import Counter
import gzip,math,resource,sys,time

def cpu():
 a=resource.getrusage(resource.RUSAGE_SELF)
 return a.ru_utime+a.ru_stime

ARM='Clean1400-25'

def convert(arr,Box):
 return [Box(int(x[0]),tuple(map(float,x[1:5])),float(x[5])) for x in arr]

def append_final(raw,wt,head,added,*,Box,nms,fuse,make_pool,rerank_pool):
 # original pinned clean s0_core.image_s0 ingress, plus one final native x2 at the tail.
 keys=[i for i in range(26) if i!=19]
 assert set(raw)==set(keys) and math.isclose(sum(wt[i] for i in keys),42.5)
 orig={i:convert(raw[i],Box) for i in keys}
 already=set(range(12))|{15,23,24}
 pp={i:orig[i] if i in already else nms([b for b in orig[i] if b.confidence>=.001],.7) if i==25 else nms(orig[i],.7) for i in keys}
 fused=fuse([pp[i] for i in keys]+[nms(added,.7)],.75,[wt[i] for i in keys]+[2.])
 pool,kinds=make_pool(fused,nms(orig[22],.9),nms(orig[21],.7),44.5,4)
 return rerank_pool(pool,pp[16],pp[17],kinds,head,'TransferExpanded')

def score(mode,remaining,wall):
 assert mode in ('c4','r47') and D.name==(C4 if mode=='c4' else R47)
 assert os.getenv('INVOCATION_ID') and os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6}
 assert 0<remaining<=LIMITS['cpu_s' if mode=='c4' else 'r47_cpu_s']
 cg=Path('/sys/fs/cgroup')/next(z.split('::',1)[1].lstrip('/') for z in Path('/proc/self/cgroup').read_text().splitlines() if z.startswith('0::'))
 assert (cg/'memory.swap.max').read_text().strip()=='0'
 t=time.monotonic()
 disk_limit=LIMITS['disk' if mode=='c4' else 'r47_disk']
 def cap(res=0):
  if cpu()+res>=remaining-2 or time.monotonic()-t+res>=wall-2:raise TimeoutError('frozen CPU/wall envelope')
  if (cg/'memory.swap.current').read_text().strip()!='0':raise ValueError('swap')
  if sum(p.stat().st_size for p in D.rglob('*') if p.is_file())>=disk_limit:raise TimeoutError('output disk envelope')
 for p,h in B0.items():check(BASE/p,h)
 assert rd(BASE/'terminal.json')['score_sha256']==B0['output/complete.json']
 assert rd(BASE/'output/complete.json')['stage']=='S0_ONLY'
 sys.path[:0]=[str(BASE),str(R),str(AD)]
 from admission import RuntimeGuard
 def watch(q):
  with (D/'cpu-pressure.jsonl').open('a') as f:f.write(json.dumps(q,allow_nan=False)+'\n')
 rt=RuntimeGuard(watch)
 from score_s0_base import SPEC_HASH,PINS as SHARED_PINS,IMSHA
 from s0_core import numeric_bank,stream_mapping,image_s0
 for p,h in SHARED_PINS.items():check(R/p,h)
 check(R/'mmd_r38_r39_v16.json',SPEC_HASH)
 import numpy as np
 import joblib
 from threadpoolctl import threadpool_limits
 from e05_competition_eval import Box,validation_images,score_competition
 from r38_r39_evaluate import truth_inputs,save_bank
 from r9_cpu.d2_rt_duplicates_lib import nms
 from postproc_eval import fuse
 from research.r44_production.fusion import make_pool,rerank_pool
 def boxify(a):return convert(a,Box)
 s=rd(R/'mmd_r38_r39_v16.json')
 imgs=R/'datasets/Train2000'
 mf=R/s['manifest']['path'];check(mf,s['manifest']['sha256'])
 items=validation_images(mf,imgs)
 stems=[p.stem for p in items]
 assert len(stems)==len(set(stems))==600
 assert __import__('hashlib').sha256(''.join(p.relative_to(imgs).as_posix()+'\n' for p in items).encode()).hexdigest()==IMSHA
 for k in ('folds','truth'):
  check(R/s[k]['path'],s[k]['sha256'])
 fold={q['stem']:i for i,a in enumerate(rd(R/s['folds']['path'])['folds']) for q in a}
 assert set(fold)==set(stems)
 heads=[]
 for x in s['heads']:
  p=R/x['path'];check(p,x['sha256']);m=joblib.load(p);assert m.n_features_in_==32;heads.append(m)
 specs=rd(BASE/'output/inputs.json')['clean']
 wt={z['production_slot']:z['original_weight'] for z in rd(BASE/'stream_inventory.json')['slots']}
 ids=tuple(i for i in range(26) if i!=19)
 assert set(map(int,specs))==set(ids) and sum(wt[i] for i in ids)==42.5
 assert wt[22]==wt[21]==4
 assert specs['22']['checkpoint']=='4279eb974e510d806a704ef55af8593a88a037a8d2402db9624007ce995e7fda'
 C={}
 with threadpool_limits(limits=1):
  for j,x in specs.items():
   p=R/x['path'];check(p,x['sha256'])
   if x.get('selector'):
    sel=x['selector']; assert sel in ('rows','predictions','members.a1024.predictions','members.a1152.predictions','members.b1152.predictions','members.b1024_flip.predictions')
    import r15_score
    piece=r15_score.read(p)
    for part in sel.split('.'):piece=piece[part]
    C[int(j)]=numeric_bank(piece.items(),stems);del piece
   else:C[int(j)]=numeric_bank(stream_mapping(p),stems)
   rt.check();cap()
  ref={k:boxify(v) for k,v in stream_mapping(BASE/'output/Clean1400-25.json.gz')}
  assert list(ref)==stems
  banks={};pins={}
  if mode=='c4':
   out=rd(D/'complete.json');assert out['outcome']=='SEALED_C4_TWO' and out['verified_gpu_release']
   check(D/'gpu-result.json',out['service_sha256'])
   for x in (25,50,100):
    if x==100:
     p=IN/'endpoint/candidates.json.gz';h=PINS['bank'];cp=PINS['100']
    else:
     side=D/f'c4-e{x}.json';check(side,rd(D/'gpu-result.json')['endpoints'][str(x)])
     r=rd(side);assert r['checkpoint']==PINS[str(x)] and r['images']==600 and r['ema_updates']==CHRON[x]
     p=D/f'c4-e{x}.json.gz';h=r['candidates_sha256'];cp=r['checkpoint']
    check(p,h);banks[x]=numeric_bank(stream_mapping(p),stems);pins[x]=dict(checkpoint=cp,bank_sha256=h)
  else:
   rdir=R/'runs/ops/r47-prep-04'
   identity=[];key='e888d72ed1cb1cf7751d115a7648e0059b95c6fca63f933c7f52c10a8b0d45ed'
   records=(
    ('actual','9d1cf750bfa5564d59c9dfe246f802a879597f5b3339746fe2d69f4f93ae3671','ae7b9034956f3853097b650e1a35132eed0719e200c76e1ca508937408166201'),
    ('off8','9fe6946eca862b0e383fd32ba722c7d38ae3d92718b791a3881a750c66d01482','ccdf03ae715d6c1251c1e5754e1004d82c24f74e8b218cc28a5c89ab004a25fc'))
   for a,h,u in records:
    d=rdir/f'h600-final-{a}'/'results'
    check(d/'Final100-complete.json',h);check(d/'Final100-inputs.json',u)
    q=rd(d/'Final100-complete.json');p=rd(d/'Final100-inputs.json')
    assert q['exit_code']==0 and q['model_eval'] and q['optimizer_steps']==0 and not q['parameter_gradients_present']
    assert q['checkpoint_sha256']==key and q['mode_rows']=={a:600} and p['device']=='cpu' and p['selected']==600
    identity.append({k:p[k] for k in ('checkpoint_sha256','backbone_sha256','manifest_sha256','parameter_dtype','samples')})
    path=d/'Final100-candidates.json'; check(path,a)
    v=rd(path);assert set(v)=={a};banks[a]=numeric_bank(v[a].items(),stems);del v
    pins[a]=dict(checkpoint=key,bank_sha256=PINS[a],input_sha256=u,receipt_sha256=h)
   assert identity[0]==identity[1] and all(z.get('checkpoint')!=key for z in specs.values())
  cand={k:{} for k in banks};cn=Counter()
  cur=cpu();w0=time.monotonic();ref_cpu=ref_wall=0.
  for i,name in enumerate(stems,1):
   batch={k:C[k][name] for k in ids}
   h=heads[fold[name]]
   # Confirm identical reference rows and order for every C4 image / first32 R47 images.
   if mode=='c4' or i<=32:
    rc,rw=cpu(),time.monotonic()
    expected=image_s0(batch,wt,h,ARM)
    ref_cpu+=cpu()-rc;ref_wall+=time.monotonic()-rw
    if expected!=ref[name]:raise ValueError(f'canonical Clean S0 original REF row equality failed at ordinal {i}')
   for k,v in banks.items():
    if mode=='c4':
     r=image_s0({**batch,22:v[name]},wt,h,ARM)
    else:
     r=append_final(batch,wt,h,boxify(v[name]),Box=Box,nms=nms,fuse=fuse,make_pool=make_pool,rerank_pool=rerank_pool)
    cand[k][name]=r
    cn[k]+=r!=ref[name]
   if i==32:
    compute=cpu()-cur;clock=time.monotonic()-w0
    # R47 no longer recomputes signed baseline after the 32 exact witness images.
    if mode=='r47':compute-=ref_cpu;clock-=ref_wall
    factor=1.20
    reserve=145 if mode=='c4' else 94
    projected=cpu()+factor*compute*(600-32)/32+reserve
    projected_wall=time.monotonic()-t+factor*clock*(600-32)/32+reserve
    passed=projected<remaining-5 and projected_wall<wall-5
    emit(D/'score-admission.json',dict(witness_ref_exact_images=32,kept=True,reserved_for_scoring_core_s=reserve,
         projected_core_s=projected,projected_wall_s=projected_wall,passed=passed,gt_open=False,
         measured_path_core_s=compute,measured_path_wall_s=clock,ref_replay_core_s=ref_cpu))
    if not passed:raise TimeoutError('first32 official replay projected outside original balance')
   if i%8==0:rt.check();cap()
  for k,v in cand.items():
   cap();save_bank(D/f's0-{k}.json.gz',v)
  gt,_=truth_inputs(R,s,stems)
  assert list(gt)==stems and sum(map(len,gt.values()))==4028
  def summaries(v):
   cap();rt.check()
   return score_competition(gt,v)
  prior=rd(BASE/'output/base-scores.json')[ARM]['full']; assert abs(prior['mAP50-95']-.6048056347016479)<1e-15
  result={'REF':prior}
  for k,v in cand.items():result[str(k)]=summaries(v)
  comp='100' if mode=='c4' else 'actual'
  dy={str(k):{'vs_REF_pp':100*(result[str(k)]['mAP50-95']-prior['mAP50-95']),
             'vs_matched_control_pp':100*(result[str(k)]['mAP50-95']-result[comp]['mAP50-95'])} for k in cand}
  native={}
  if mode=='c4':
   for k,v in banks.items():
    r={s0:boxify(w) for s0,w in v.items()}
    native[str(k)]={'raw':summaries(r),'nms70':summaries({x:nms(y,.7) for x,y in r.items()})}
    del r
  cap();emit(D/'score-result.json',dict(outcome='COMPLETE',mode=mode,pool=ARM,images=600,gt=4028,
        native=native,scores=result,deltas=dy,changed_images=dict(cn),input_pins=pins,
        ref_exact_images=(600 if mode=='c4' else 32),sealed_ref_reused=True,phase='S0_ONLY',cpu_s=cpu(),wall_s=time.monotonic()-t,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        scored_gpu=False,trained=False,selection=False,test1000=False))

if __name__=='__main__':
 try:score(sys.argv[1],float(sys.argv[2]),float(sys.argv[3]))
 except Exception as e:
  emit(D/'score-error.json',dict(outcome='RESOURCE_STOP' if isinstance(e,TimeoutError) else 'ENGINEERING_STOP',
       reason=str(e),cpu_s=cpu(),scored_gpu=False,trained=False,selection=False,test1000=False))
  raise
