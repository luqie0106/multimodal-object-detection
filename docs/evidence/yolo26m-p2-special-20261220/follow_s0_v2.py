"""Fixed YOLO E40 same-slot replacement; equal-budget E40/E20 pair append. No training."""
import argparse,gzip,hashlib,importlib.util,json,os,resource,sys,time
from pathlib import Path
ROOT=Path.home()/'projects/mmd'; X=ROOT/'runs/research'
OLD=X/'astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a'
OLD_SOURCE=OLD.with_name(OLD.name+'-source')/'mature_s0.py'
OLD_CODE='d0d1e46ada748a98d4abcb3ceffe811d14b40e517997150e23898e0616ea376d'
OLD_COMPLETE='2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311'
OLD_A_BIT='89481bf1f3b6e314b32493349354161d4cb68a66266e3412fc9aaad4fb7bf719'
OLD_NO_LABEL='054a1ddb556bb7edaed9af6bf97df11f38cb563e7389a5d5dfdf0a267f757e71'
SLOT='F1/r0_1024'; SLOT_I=6; WEIGHT=7/22
OWNER='Sentinel_fa91f1151b6c81918d1e26f51a873676'
OUT=X/'astra-r7-yolo26m-same-slot-equal-joint-20261220a'
RUNS=('replace_p2_e40','replace_stock_e40','joint_e40','joint_e20')
def need(x,m):
 if not x:raise RuntimeError(m)
def pmodule():
 need(hashlib.sha256(OLD_SOURCE.read_bytes()).hexdigest()==OLD_CODE,'pinned original mature source')
 sp=importlib.util.spec_from_file_location('yolo_R7_frozen_S0',OLD_SOURCE)
 m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m);return m
def arm(mode,parent,source):
 need(len(parent)==27,'parent slot count')
 if mode.startswith('replace_'):
  name=mode[len('replace_'):]
  need(name in ('p2_e40','stock_e40'),'one prereg E40 same-slot replace only')
  cc=list(parent);cc[SLOT_I]=source[name]
  need(all(a is b for i,(a,b) in enumerate(zip(cc,parent)) if i!=SLOT_I),'non-target identity changed')
  return cc
 ep=mode[len('joint_'):]
 need(mode in ('joint_e40','joint_e20'),'one joint per fixed epoch only')
 return [*parent,source['p2_'+ep],source['stock_'+ep]]
def weights(np,parent,mode):
 need(len(parent)==27 and abs(float(parent[SLOT_I])-WEIGHT)<1e-12,'wrong original YOLO11/R0 slot weight')
 if mode.startswith('replace_'):return parent.copy()
 need(mode in ('joint_e40','joint_e20'),'wrong mode')
 return np.r_[parent,np.array([1.,1.])]
def cold(M):
 import numpy as np
 M.cold()
 bank={k:object() for k in M.YB};parent=[object() for _ in range(27)]
 w=np.ones(27);w[SLOT_I]=WEIGHT;frozen=w.copy()
 for mode in RUNS:
  c=arm(mode,parent,bank);v=weights(np,w,mode)
  need(np.array_equal(w,frozen) and np.array_equal(v[:27],frozen),'parent including weights immutable')
  if mode.startswith('replace_'):
   need(len(c)==len(v)==27 and c[SLOT_I] is bank[mode.removeprefix('replace_')] and np.all(v==w),'exact substitution fixture')
  else:
   e=mode[-3:]
   need(len(c)==len(v)==29 and c[:27]==parent and c[27] is bank['p2_'+e] and c[28] is bank['stock_'+e] and tuple(v[-2:])==(1,1) and abs(v.sum()-w.sum()-2)<1e-12,'equal total joint fixture')
 print('PASS_EXACT_R0_SLOT_ID_AND_EQUAL_TOTAL_JOINT_PARAMETER_FIXTURES')
def work(M,o,authority):
 start=time.monotonic();opened=False
 need(authority==OWNER and o==OUT and not o.exists(),'owner or fresh exact output mismatch')
 need(Path.cwd()==ROOT and os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1 and Path(sys.executable).resolve().is_relative_to(Path.home()/'miniconda3/envs/fusion'),'CUDA-hidden fusion single CPU only')
 need(M.available()>=3*2**30,'physical memory admission <3GiB')
 M.pin(OLD/'complete.json',OLD_COMPLETE);prev_parent=M.rd(M.pin(OLD/'A-bit-parity.json',OLD_A_BIT))
 prev_blind=M.rd(M.pin(OLD/'pre-label-seal.json',OLD_NO_LABEL))
 need(prev_parent['outcome']=='EXACT_A_BOTH_POOLS_1200_IMAGES' and prev_parent['labels_read'] is False and prev_blind['labels_read'] is False and len(prev_blind['predictions'])==8,'prior exact read-only parity and approvals')
 for fn,h in prev_blind['predictions'].items():M.pin(OLD/fn,h)
 def audit(event,args):
  if event in ('subprocess.Popen','os.system','os.posix_spawn','socket.connect'):raise PermissionError('pure offline')
  if not opened and event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0]))
   if p.name in {'truth.json.gz','gt.json','labels.json'} or (p.suffix=='.txt' and 'labels' in p.parts):raise PermissionError('no labels before all prediction seals')
 sys.addaudithook(audit)
 o.mkdir(mode=0o700);(o/'numba-cache').mkdir()
 os.environ['NUMBA_CACHE_DIR']=str(o/'numba-cache')
 def beat():
  need('torch' not in sys.modules and not (o/'pause.request').exists(),'no torch or paused')
  u=resource.getrusage(resource.RUSAGE_SELF)
  need(u.ru_maxrss*1024<5*2**30 and M.available()>int(1.15*2**30),'measured resource guard')
  swap=next(l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmSwap:'))
  need(int(swap.split()[1])==0,'scorer may not swap')
  return dict(cpu_s=u.ru_utime+u.ru_stime,wall_s=time.monotonic()-start,peak_rss_bytes=u.ru_maxrss*1024)
 Orig=M.mod(M.pin(M.AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'yolo_follow_original_A')
 Orig.select_overlay(M.rd(M.pin(M.AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449')))
 for p,h in Orig.SOURCE_PINS.items():M.pin(p,h)
 sys.path[:0]=[str(ROOT),str(Orig.LB)]
 import numpy as np
 E=M.mod(M.pin(ROOT/'e05_competition_eval.py',M.E_SHA),'yolo_follow_original_e05')
 O=M.mod(Orig.CORE,'yolo_follow_core')
 LF=M.mod(Orig.LB/'e6_mature_replay.py','yolo_follow_L6')
 BF=M.mod(Orig.LB/'lb_frozen_mature_replay.py','yolo_follow_B10')
 l,_=LF.bank(O);b=BF.swb(O);idx=O.labels.index('C3');stems=O.stems
 need(len(stems)==600 and len(O.labels)==25 and O.labels[SLOT_I]==SLOT and O.streams[SLOT_I][0]==SLOT and SLOT_I not in [idx,O.ix['R6'],O.ix['R7']],'single verified R0 replacement identity')
 raw=M.gz(M.pin(Orig.H2/'h600/native.json.gz',Orig.SOURCE_PINS[Orig.H2/'h600/native.json.gz']))
 h2=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in stems})
 h2={s:O.nms([x for x in v if x.confidence>=.001],.7) for s,v in h2.items()};del raw
 aa={p:M.gz(M.pin(M.A/f'{p}-noGT.json.gz',v[0])) for p,v in M.P.items()}
 nb=M.rd(M.pin(M.N/'complete.json',M.N_SUM))
 inlet=M.rd(M.pin(M.N/'pre-label-seal.json',nb['pre_label_seal_sha256']))
 need(inlet['labels_read'] is False and inlet['same_image_sha_each'],'fixed once validated native input')
 banks={}
 for k,(count,digest) in M.YB.items():
  name,ep=k.split('_');spec=inlet['source'][k];need(spec['candidate_sha256']==digest and spec['rows']==count,'prior verified intake')
  f=M.pin(M.Y/'h600'/name/ep/'candidates.jsonl.gz',digest)
  rx=M.rd(M.pin(f.with_name('receipt.json'),spec['export_receipt_sha256']))
  need(rx['arm']==name and rx['epoch']==int(ep[1:]) and rx['image_count']==600 and rx['candidate_count']==count and not rx['read_labels'],'stage correctness')
  with gzip.open(f,'rt') as fp: lines=[json.loads(z) for z in fp]
  d={Path(z['image']).stem:z['rows'] for z in lines}
  need(len(lines)==len(d)==600 and set(d)==set(stems) and sum(map(len,d.values()))==count,'payload count/axes')
  banks[k]=O.E.unpack(d)
 def parent(s):
  pp=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];pp[idx]=h2[s];return pp
 frozen={};prediction={};book={}
 for pool,(_,_,total) in M.P.items():
  O.switch(pool)
  with BF.append(O,np,2):
   w0=O.ww.copy();need(len(w0)==27 and w0[idx]==4 and w0.sum()==total and abs(float(w0[SLOT_I])-WEIGHT)<1e-12,'exact A donor vector and slot')
   need(list(aa[pool])==stems and prev_parent['pools'][pool]['stem_count']==600 and prev_parent['pools'][pool]['parent_sha256']==M.P[pool][0],'exact previous bitwise proof linkage')
   # Small exact byte witness of the SAME immutable assets; do not recompute the earlier full A pass.
   for s in stems[::101]:
    out0=[[q.category,*q.xywh,q.confidence] for q in O.compose(parent(s),s,'REF')['REF']]
    need(list(map(M.enc,out0))==list(map(M.enc,aa[pool][s])),'A environment attestation '+pool+' '+s)
   frozen[pool]=dict(names=[*O.labels,'L6','B10'],weights=w0.tolist(),r0_raw_rows=sum(len(O.streams[SLOT_I][1][s]) for s in stems),a_sample_n=len(stems[::101]))
 # Preserve genuine global priority: all six E40 pool/recipe cells before either E20 joint cell.
 for mode in RUNS:
  for pool,(_,_,total) in M.P.items():
   O.switch(pool)
   with BF.append(O,np,2):
    w0=O.ww.copy()
    need(np.array_equal(w0,np.array(frozen[pool]['weights'])),'unchanged per-pool A vector after switch')
    O.ww=weights(np,w0,mode)
    isreplace=mode.startswith('replace_')
    need(abs(O.ww.sum()-(total+(0 if isreplace else 2)))<1e-12 and np.array_equal(O.ww[:27],w0),'only targeted recipe transform')
    d={}
    for i,s in enumerate(stems):
     if i%50==0:print('FOLLOW_LABELFREE',pool,mode,i,beat(),flush=True)
     ss={k:v[s] for k,v in banks.items()}
     pp=arm(mode,parent(s),ss)
     z=O.compose(pp,s,'REF')['REF']
     d[s]=[[q.category,*q.xywh,q.confidence] for q in z]
    fn=f'{pool}-{mode}-noGT.json.gz'; prediction[fn]=M.emit(o/fn,d)
    book[fn]=dict(rows=sum(map(len,d.values())),streams=len(O.ww),weights=O.ww.tolist(),pool_weight=float(O.ww.sum()),
                  replaced_slot=SLOT if isreplace else None)
 for f,h in prediction.items():M.pin(o/f,h)
 seal=M.emit(o/'pre-label-seal.json',dict(outcome='ALL_NEW_S0_BANKS_BEFORE_GT',labels_read=False,authority=authority,prior_A_proof_sha256=OLD_A_BIT,prior_score_receipt_sha256=OLD_COMPLETE,old_preregistered_slot=SLOT,old_slot_index=SLOT_I,old_slot_weight=WEIGHT,new_recipes=book,A_base=frozen,outputs=prediction))
 opened=True
 EA=M.mod(M.pin(X/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'yolo_follow_gt')
 BA=M.mod(M.pin(X/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'yolo_follow_pair')
 spec,cano=EA.canonical();need(list(cano)==stems,'same 600 names')
 group,novel=EA.subgroup_inputs(spec,stems);gt=BA.truth_from_spec(EA,spec,stems,E)
 w,n=BA.get_weights(E,np,group,stems,novel,gt)
 dims=M.rd(M.pin(M.DIMS,M.DIMS_SHA));need(set(dims)==set(stems),'canonical dimensions')
 cat=np.array([q.category for s in stems for q in gt[s]])
 area=np.array([q.xywh[2]*q.xywh[3]*dims[s][0]*dims[s][1] for s in stems for q in gt[s]])
 old=M.rd(M.pin(OLD/'complete.json',OLD_COMPLETE));pairs={};scores={}
 def ref(p,label):
  f=M.pin(OLD/f'{p}-{label}.npz',old['paired_assets'][f'{p}-{label}.npz'])
  with np.load(f,allow_pickle=False) as z:
   need(z['stems'].tolist()==stems and z['ap'].shape[0]==608 and z['winners'].shape==(4028,10),'exact earlier winner axis')
   return {k:z[k] for k in ('ap','winners','per_class')}
 def val(p,arm0,preds):
  q=BA.assess(E,np,gt,preds,stems,w,n,beat,official=True)
  f=o/f'{p}-{arm0}.npz';pairs[f.name]=M.atomic_file(f,lambda h:np.savez_compressed(h,stems=stems,ap=q['ap'],winners=q['winners'],per_class=q['per_class']))
  return q
 def met(q):
  n=q['ap'][0];return dict(mAP=float(n[0]),AP50=float(n[1]),AP75=float(n[6]),AP90=float(n[9]),AP95=float(n[10]))
 def cmp(q,r):
  d=q['ap']-r['ap'];u=q['winners']>=0;v=r['winners']>=0
  return dict(pp=float(d[0,0]),ci95_pp=np.quantile(d[1:601,0],[.025,.975]).tolist(),by_iou_pp=d[0,1:11].tolist(),fold_pp=d[601:606,0].tolist(),gained=(u&~v).sum(0).tolist(),lost=(v&~u).sum(0).tolist())
 for p in M.P:
  a=ref(p,'A');existing={k:ref(p,k) for k in M.YB}
  pred={k:M.gz(M.pin(o/f'{p}-{k}-noGT.json.gz',prediction[f'{p}-{k}-noGT.json.gz'])) for k in RUNS}
  z={k:val(p,k,v) for k,v in pred.items()}
  summary={k:dict(met(v),vs_A=cmp(v,a)) for k,v in z.items()}
  for k in ('replace_p2_e40','replace_stock_e40'):
   summary[k]['vs_corresponding_single_append']=cmp(z[k],existing[k.removeprefix('replace_')])
  joint={}
  for ep in ('e40','e20'):
   j=z['joint_'+ep];u=j['winners']>=0;mask=a['winners']<0
   p2=existing['p2_'+ep];stock=existing['stock_'+ep];x=p2['winners']>=0;y=stock['winners']>=0
   joint[ep]={'vs_p2_single_plus2':cmp(j,p2),'vs_stock_single_plus2':cmp(j,stock),
              'joint_new_neither_single':(mask&u&~x&~y).sum(0).tolist(),
              'single_new_missing_from_joint':(mask&~u&(x|y)).sum(0).tolist(),
              'new_joint_and_either_single':(mask&u&(x|y)).sum(0).tolist()}
  scores[p]=dict(A=met(a),prior_appends={k:met(v) for k,v in existing.items()},measured=summary,
                 direct_replacement_p2_minus_stock=cmp(z['replace_p2_e40'],z['replace_stock_e40']),joint_vs_archived_singles=joint,
                 new_gt_replace_overlap=M.pair_overlap(np,a,z['replace_p2_e40'],z['replace_stock_e40'],cat,area,E.CLASSES),
                 class_ap={k:dict(zip(E.CLASSES,v['per_class'].tolist())) for k,v in z.items()},
                 size_ap={k:M.size_assess(E,gt,v,stems,dims,beat) for k,v in pred.items()})
 M.emit(o/'complete.json',dict(outcome='COMPLETE_YOLO_TRUE_SAME_SLOT_AND_EQUAL_WEIGHT_JOINT_H600_DUAL',authority=authority,previous_complete_sha256=OLD_COMPLETE,
  exact_prelabel_sha256=seal,A_reused_prior_exact_bitwise_sha256=OLD_A_BIT,existing_score_banks_recomputed=False,official=scores,paired_assets=pairs,resources=beat(),gpu_seconds=0,training=False,test1000=False,production=False,submission=False))
def main():
 import fcntl
 p=argparse.ArgumentParser();p.add_argument('--cold',action='store_true');p.add_argument('--authority');p.add_argument('--output',type=Path);q=p.parse_args()
 M=pmodule()
 if q.cold:return cold(M)
 with M.LOCK.open('r+b') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  return work(M,q.output.resolve(),q.authority)
if __name__=='__main__':main()
