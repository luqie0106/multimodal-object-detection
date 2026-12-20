"""Four frozen E20/E40 native single-stream appends to the exact mature A S0 parent."""
import argparse,fcntl,gzip,hashlib,importlib.util,json,math,os,resource,struct,sys,tempfile,time
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean
R=Path.home()/'projects/mmd'; X=R/'runs/research'
A=X/'astra-fusion-round3-a-20261219a-r1'; AS=A.with_name(A.name+'-source')
Y=X/'astra-round7-yolo26m-p2-stock-e40-20261220a'; N=Y/'r7-paired-cpu-native-20261220a'
A_SUM='719d331f232ac22b805c1290af2a6a532950c284b6f0871683655c30adc848eb'
N_SUM='671ab38004bd8481b2b5fba8d459dfabc9b6ba5f95eccbf011f5d87b8ea58af6'
E_SHA='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
P={'P13E2':('1423133c99465cf625584b01b1697a1a32b86ecd3f6b70f3dc484519c93593d9','bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd',46.5),
   'P2E2':('2100a414d08200248ec9b4729560d95888b452b35d60f45e5eaeeb3592f9cef5','a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95',42.5)}
YB={'p2_e20':(95875,'a0339c8855a267c0e0df8af0d85071f1c263222fea97d8745d70710c8a448076'),
    'stock_e20':(82182,'7322ce2c3c9e1adc5805cc458cc471d2700863aac751b96e9cff2bee19740620'),
    'p2_e40':(54962,'b1450a96e98b1474ee7b6c67ed4e8d97bdd27629540877c2b329824dcc6a9259'),
    'stock_e40':(50490,'735a8f02db4ea8dc79ca7647fcf08cfc9ed2533312ef7ed19507c792361354be')}
RANGES={'small':(0,32**2),'medium':(32**2,96**2),'large':(96**2,float('inf'))}
DIMS=R/'runs/val/mmd-r9b/joint-v1/dimensions.json'
DIMS_SHA='28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662f7a4ea9656bf74188'

APPEND=2
LOCK=R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
def need(c,s):
 if not c:raise RuntimeError(s)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def pin(p,h):
 need(p.is_file() and not p.is_symlink() and sha(p)==h,'exact source bytes '+str(p));return p
def rd(p):return json.loads(p.read_bytes())
def gz(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def mod(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def sync(p):
 fd=os.open(p,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def atomic_file(out,writer):
 t=out.with_name('.'+out.name+'.pending')
 with t.open('xb') as f:writer(f);f.flush();os.fsync(f.fileno())
 os.link(t,out);t.unlink();sync(out.parent)
 return sha(out)
def emit(p,x):
 b=json.dumps(x,allow_nan=False,separators=(',',':')).encode()+b'\n'
 if p.suffix=='.gz':b=gzip.compress(b,1,mtime=0)
 return atomic_file(p,lambda f:f.write(b))
def enc(z):return struct.pack('!B5d',int(z[0]),*z[1:])
def available():
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
 raise RuntimeError('no live host available-memory value')
def cold():
 import numpy as np
 E=mod(pin(R/'e05_competition_eval.py',E_SHA),'s0_yolo_original_e05_cold')
 b=E.Box(0,(.5,.5,.2,.2),.9)
 need(abs(E.score_competition({'a':[b]},{'a':[b]})['mAP50-95']-100/(101*12))<1e-12,'incorrect E05 fixture')
 with tempfile.TemporaryDirectory() as td:
  d=Path(td); k=d/'seal.json';g=d/'before.json.gz';n=d/'pair.npz'
  hk=emit(k,{'a':1});need(hk==sha(k) and rd(k)=={'a':1},'JSON hash parity')
  emit(g,{'a':1});need(gz(g)==rd(k),'gzip/JSON parity')
  atomic_file(n,lambda f:np.savez_compressed(f,stems=np.array(['a']),winners=np.array([[1,-1]])))
  with np.load(n,allow_pickle=False) as f:need(f['stems'].tolist()==['a'] and f['winners'].tolist()==[[1,-1]],'NPZ roundtrip')
  try: emit(k,{'a':2})
  except FileExistsError: pass
  else: raise RuntimeError('nonfresh writer allowed clobber')
  need(rd(k)=={'a':1},'confirmed original retained')
 # Same class: low-IoU unclaimed in-bin target may not be preempted by an out-of-bin target.
 # First unmatched out-of-bin prediction is ignored; later in-bin true hit scores unpenalized.
 d={'a':[128,128]};t={'a':[E.Box(0,(.2,.2,.1,.1)),E.Box(0,(.7,.7,.4,.4))]}
 pr={'a':[[0,.7,.7,.4,.4,.98],[0,.45,.2,.4,.4,.96],[0,.2,.2,.1,.1,.89]]}
 z=size_assess(E,t,pr,['a'],d,lambda:None)
 need(z['small']['gt']==1 and abs(z['small']['mAP50-95']-100/101)<1e-12,'size out-of-bin ignore fixture')
 need(z['small']['classes']['boat'] is None,'zero support AP must be undefined')
 pr={'a':[[0,.45,.1,.1,.1,.98],[0,.2,.2,.1,.1,.89]]}
 z=size_assess(E,t,pr,['a'],d,lambda:None)
 need(abs(z['small']['mAP50-95']-50/101)<1e-12,'size in-bin false positive fixture')

 print('PASS_FIXTURE_E05_JSON_GZIP_NPZ_FRESHNESS')

def size_assess(E,gt,packed,stems,dims,beat):
 """E05-style fixed Top100 and strict AP101, split by disjoint original-pixel areas."""
 cls=range(len(E.CLASSES)); th=E.IOU_THRESHOLDS
 target=defaultdict(list); ranked=defaultdict(list)
 for img in stems:
  w,h=dims[img]
  for b in gt[img]:
   target[img,b.category].append((b.xyxy,b.xywh[2]*b.xywh[3]*w*h))
  rows=[E.Box(int(z[0]),tuple(z[1:5]),z[5]) for z in packed[img]]
  for b in E.top_predictions(rows):
   ranked[b.category].append((img,b.confidence,b.xyxy,b.xywh[2]*b.xywh[3]*w*h))
 out={a:{'classes':{},'gt':0} for a in RANGES}
 for cat in cls:
  beat()
  rr=[]
  for img,score,xy,area in sorted(ranked[cat],key=lambda z:-z[1]):
   cand=sorted([(i,E.iou(xy,xy2),gt_area) for i,(xy2,gt_area) in enumerate(target[img,cat])],key=lambda z:-z[1])
   rr.append((img,area,cand))
  for key,(lo,hi) in RANGES.items():
   count=sum(lo<=a<hi for img in stems for xy,a in target[img,cat]); out[key]['gt']+=count
   if count==0:
    out[key]['classes'][E.CLASSES[cat]]=None;continue
   vals=[]
   for t in th:
    used_in=set();used_out=set();matches=[]
    for img,area,cand in rr:
     best=None
     for idx,ov,ga in cand:
      if ov<t:break
      ident=img,idx
      if lo<=ga<hi and ident not in used_in: best=ident;break
     if best is not None:
      used_in.add(best);matches.append(True);continue
     ignore=None
     for idx,ov,ga in cand:
      if ov<t:break
      ident=img,idx
      if not lo<=ga<hi and ident not in used_out:ignore=ident;break
     if ignore is not None:
      used_out.add(ignore);continue
     if lo<=area<hi:matches.append(False)
    vals.append(E.ap101(matches,count))
   out[key]['classes'][E.CLASSES[cat]]={'gt':count,'mAP50-95':mean(vals),'by_iou':dict(zip((f'{t:.2f}' for t in th),vals))}
 for a,v in out.items():
  present=[z for z in v['classes'].values() if z is not None]
  v['macro_n_classes']=len(present)
  v['mAP50-95']=mean(z['mAP50-95'] for z in present) if present else None
  v['by_iou']={f'{t:.2f}':mean(z['by_iou'][f'{t:.2f}'] for z in present) for t in th} if present else None
 return out
def pair_overlap(np,a,p2,stock,cat,area,classes):
 w=a['winners']>=0;x=p2['winners']>=0;y=stock['winners']>=0
 need(w.shape==x.shape==y.shape==(len(cat),10),'winner/GT axis')
 mm={'A_missing':~w, 'new_p2':x&~w, 'new_stock':y&~w,'new_both':x&y&~w,
     'new_only_p2':x&~y&~w,'new_only_stock':y&~x&~w,'lost_p2':w&~x,'lost_stock':w&~y}
 views={'all':np.ones(len(cat),bool)}
 views.update({p:(area>=lo)&(area<hi) for p,(lo,hi) in RANGES.items()})
 views.update({name:cat==i for i,name in enumerate(classes)})
 return {k:{q:m[ok].sum(axis=0).tolist() for q,m in mm.items()} for k,ok in views.items()}

def work(o,authority):
 start=time.monotonic(); opened=False
 need(authority=='Sentinel_112668c276dc81919b1263859b2245eb','must be exact latest YOLO owner authorization')
 need(Path.cwd()==R and os.getenv('CUDA_VISIBLE_DEVICES')=='' and Path(sys.executable).resolve().is_relative_to(Path.home()/'miniconda3/envs/fusion'),'only CUDA-hidden exact CPU environment')
 need(len(os.sched_getaffinity(0))==1 and o.parent==X and o.name=='astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a' and not o.exists(),'fresh native single-core S0 scope')
 need(available()>=3*2**30,'physical memory admission <3 GiB')
 def audit(event,args):
  if event in ('subprocess.Popen','os.system','os.posix_spawn','socket.connect'):raise PermissionError('offline pure CPU scorer')
  if not opened and event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0]))
   if p.name in {'truth.json.gz','gt.json','labels.json'} or (p.suffix=='.txt' and 'labels' in p.parts):raise PermissionError('labels only after both-pool all-arm seal')
 sys.addaudithook(audit)
 o.mkdir(mode=0o700); (o/'numba-cache').mkdir()
 os.environ['NUMBA_CACHE_DIR']=str(o/'numba-cache')
 def beat():
  need('torch' not in sys.modules and not (o/'pause.request').exists(),'CPU-only or requested stop')
  u=resource.getrusage(resource.RUSAGE_SELF)
  need(u.ru_maxrss*1024<5*2**30 and available()>int(1.15*2**30),'measured host/process memory guard')
  swap=next(i for i in Path('/proc/self/status').read_text().splitlines() if i.startswith('VmSwap:'))
  need(int(swap.split()[1])==0,'scorer process must not swap')
  return dict(cpu_s=u.ru_utime+u.ru_stime,wall_s=time.monotonic()-start,peak_rss_bytes=u.ru_maxrss*1024)
 pin(A/'complete.json',A_SUM)
 native=rd(pin(N/'complete.json',N_SUM))
 need(native['outcome']=='COMPLETE_FOUR_ARM_NATIVE_H600_E05_WITH_COVERAGE_AND_GREEDY_MATCH' and native['gpu'] is False,'incorrect native scoring scope')
 s=rd(pin(N/'pre-label-seal.json',native['pre_label_seal_sha256']))
 need(s['same_image_sha_each'] and s['labels_read'] is False and s['scorer_sha256']==E_SHA,'native lineage')
 M=mod(pin(AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'r7_yolo_original_A')
 M.select_overlay(rd(pin(AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449')))
 for p,h in M.SOURCE_PINS.items():pin(p,h)
 sys.path[:0]=[str(R),str(M.LB)]
 import numpy as np
 E=mod(pin(R/'e05_competition_eval.py',E_SHA),'r7_yolo_unchanged_e05')
 O=mod(M.CORE,'r7_yolo_mature_core')
 LF=mod(M.LB/'e6_mature_replay.py','r7_yolo_e6_frozen')
 BF=mod(M.LB/'lb_frozen_mature_replay.py','r7_yolo_lb_frozen')
 l,_=LF.bank(O);b=BF.swb(O);idx=O.labels.index('C3');stems=O.stems
 need(len(stems)==600 and len(O.labels)==25,'H600 core shape')
 raw=gz(pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz']))
 h2=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in stems})
 h2={s:O.nms([x for x in v if x.confidence>=.001],.7) for s,v in h2.items()};del raw
 aa={p:gz(pin(A/f'{p}-noGT.json.gz',v[0])) for p,v in P.items()}
 need(all(list(aa[p])==stems for p in P),'A stems order differs')
 banks={}
 for key,(num,digest) in YB.items():
  arm,ep=key.split('_');spec=s['source'][key];need(spec['candidate_sha256']==digest and spec['rows']==num,'native evidence mismatch')
  px=pin(Y/'h600'/arm/ep/'candidates.jsonl.gz',digest)
  rx=rd(pin(px.with_name('receipt.json'),spec['export_receipt_sha256']))
  need(rx['candidate_sha256']==digest and rx['candidate_count']==num and rx['epoch']==int(ep[1:]) and rx['arm']==arm,'native paired arm mismatch')
  with gzip.open(px,'rt') as f:
   lines=[json.loads(row) for row in f]
  need(len(lines)==600 and len({Path(z['image']).stem for z in lines})==600,'no extra images or duplicate basename overwrite')
  d={Path(z['image']).stem:z['rows'] for z in lines}
  need(set(d)==set(stems) and sum(map(len,d.values()))==num,'matched image axes and candidate parity')
  for v in d.values():
   need(len(v)<=300 and all(len(x)==6 and type(x[0]) is int and 0<=x[0]<12 and all(math.isfinite(z) and 0<=z<=1 for z in x[1:]) and x[3]>0 and x[4]>0 and x[5]>=.001 for x in v),'native E2E range')
   need(all(x[5]>=z[5] for x,z in zip(v,v[1:])),'preserve native rank/ties')
  banks[key]=O.E.unpack(d)
 def composed(pool,s,add=None):
  pp=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];pp[idx]=h2[s]
  if add is not None:pp.append(add)
  return [[q.category,*q.xywh,q.confidence] for q in O.compose(pp,s,'REF')['REF']]
 matched={}
 for p,(_,_,baseW) in P.items():
  O.switch(p); rows=0
  with BF.append(O,np,2):
   need(len(O.ww)==27 and O.ww[idx]==4 and O.ww.sum()==baseW,'unchanged exact A weight/slots')
   for i,stem in enumerate(stems):
    if i%50==0:print('A_BITPARITY',p,i,beat(),flush=True)
    one=composed(p,stem)
    need(list(map(enc,one))==list(map(enc,aa[p][stem])),'baseline parity failed '+p+' '+stem)
    rows+=len(one)
  matched[p]={'stem_count':len(stems),'serialized_rows':rows,'parent_sha256':P[p][0],'sum_weight':baseW,'streams':27}
 pin(A/'complete.json',A_SUM)
 aSeal=emit(o/'A-bit-parity.json',{'outcome':'EXACT_A_BOTH_POOLS_1200_IMAGES','pools':matched,'labels_read':False,'authority':authority,'native_complete_sha256':N_SUM})
 hashes={};capacity={}
 for p,(_,_,baseW) in P.items():
  O.switch(p)
  with BF.append(O,np,3):
   need(len(O.ww)==28 and O.ww[idx]==4 and O.ww[-1]==APPEND and O.ww.sum()==baseW+APPEND,'prospective append exact 1 slot weight 2')
   for arm in YB:
    d={}
    for i,s in enumerate(stems):
     if i%50==0:print('YOLO_S0',p,arm,i,beat(),flush=True)
     d[s]=composed(p,s,banks[arm][s])
    key=f'{p}-{arm}-noGT.json.gz';hashes[key]=emit(o/key,d);capacity[key]=sum(map(len,d.values()))
 for name,h in hashes.items():pin(o/name,h)
 pre=emit(o/'pre-label-seal.json',{'authority':authority,'A_bit_parity_sha256':aSeal,'predictions':hashes,'rows':capacity,'append_weight':APPEND,'candidate_shas':YB,'assembly':'native E20/E40 E2E Top300, .001 unchanged, no replicate TTA/NMS/calibration or architecture mixing','labels_read':False})
 opened=True
 EA=mod(pin(X/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'r7_yolo_ea')
 BA=mod(pin(X/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'r7_yolo_ba')
 spec,canon=EA.canonical();need(list(canon)==stems,'official E05 axes')
 group,novel=EA.subgroup_inputs(spec,stems)
 gt=BA.truth_from_spec(EA,spec,stems,E);w,n=BA.get_weights(E,np,group,stems,novel,gt)
 dims=rd(pin(DIMS,DIMS_SHA));need(set(dims)==set(stems),'size H600 dimensions scope')
 cat=np.array([g.category for s0 in stems for g in gt[s0]])
 area=np.array([g.xywh[2]*g.xywh[3]*dims[s0][0]*dims[s0][1] for s0 in stems for g in gt[s0]])
 need(len(area)==4028 and len(cat)==len(area),'exact H600 GT ordering')

 pairs={}
 def val(name,v):
  q=BA.assess(E,np,gt,v,stems,w,n,beat,official=True)
  f=o/(name+'.npz')
  pairs[f.name]=atomic_file(f,lambda h:np.savez_compressed(h,stems=stems,ap=q['ap'],winners=q['winners'],per_class=q['per_class']))
  return q
 def summ(q):
  ap=q['ap'][0]
  return dict(mAP=float(ap[0]),AP50=float(ap[1]),AP75=float(ap[6]),AP90=float(ap[9]),AP95=float(ap[10]))
 def cmp(q,r):
  d=q['ap']-r['ap'];x=q['winners']>=0;y=r['winners']>=0
  return dict(pp=float(d[0,0]),ci95_pp=np.quantile(d[1:601,0],[.025,.975]).tolist(),by_iou_pp=d[0,1:11].tolist(),fold_pp=d[601:606,0].tolist(),
   new_scene_pp=float(d[606,0]),shared_scene_pp=float(d[607,0]),by_class_pp=dict(zip(E.CLASSES,(q['per_class']-r['per_class']).mean(1).tolist())),gained=(x&~y).sum(0).tolist(),lost=(y&~x).sum(0).tolist())
 scores={}
 for p,(_,ledger,_) in P.items():
  a=val(p+'-A',aa[p])
  with np.load(pin(A/f'{p}-paired.npz',ledger),allow_pickle=False) as f:
   need(np.max(abs(f['ap']-a['ap'][:606]))<1e-8 and np.array_equal(f['winners']>=0,a['winners']>=0),'archived A official score parity')
  preds={k:gz(pin(o/f'{p}-{k}-noGT.json.gz',hashes[f'{p}-{k}-noGT.json.gz'])) for k in YB}
  y={k:val(p+'-'+k,d) for k,d in preds.items()}
  scores[p]={'A':summ(a),**{k:dict(summ(v),vs_A=cmp(v,a)) for k,v in y.items()},
     'paired_p2_vs_stock':{ep:cmp(y['p2_'+ep],y['stock_'+ep]) for ep in ('e20','e40')},
     'unique_new_gt':{ep:pair_overlap(np,a,y['p2_'+ep],y['stock_'+ep],cat,area,E.CLASSES) for ep in ('e20','e40')},
     'class_AP_each_IoU':{k:dict(zip(E.CLASSES,v['per_class'].tolist())) for k,v in {'A':a,**y}.items()},
     'size_AP':{k:size_assess(E,gt,v,stems,dims,beat) for k,v in {'A':aa[p],**preds}.items()}}
 native_sizes={k:size_assess(E,gt,{s0:[[q.category,*q.xywh,q.confidence] for q in v] for s0,v in bank.items()},stems,dims,beat) for k,bank in banks.items()}
 for p in scores: need(len(scores[p]['size_AP'])==5,'two pools, five arms each')
 emit(o/'complete.json',dict(outcome='COMPLETE_YOLO_P2_STOCK_E20_E40_MATURE_A_S0_H600_DUAL',native_size_ap=native_sizes,size_protocol='disjoint COCO area cutoffs in original px; retained E05 fixed global Top100, in-bin GT priority, out-of-bin same-class GT match is ignored once; unmatched prediction outside bin ignored; strict E05 AP101; empty-bin classes null and excluded from bin macro; units fractions',authority=authority,A_parent_sha256=A_SUM,A_bit_parity_sha256=aSeal,pre_label_sha256=pre,append_weight=APPEND,official=scores,paired_assets=pairs,resources=beat(),gpu_seconds=0,training=False,test1000=False,production=False,submission=False))
def main():
 a=argparse.ArgumentParser();a.add_argument('--cold',action='store_true');a.add_argument('--output',type=Path);a.add_argument('--authority')
 args=a.parse_args()
 if args.cold:return cold()
 with LOCK.open('r+b') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  return work(args.output.resolve(),args.authority)
if __name__=='__main__':main()
