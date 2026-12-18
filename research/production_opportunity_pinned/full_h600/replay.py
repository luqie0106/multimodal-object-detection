"""Locked 1280 x strict B2 reserve, full two-pool H600. No training/inference, Test1000 or production."""
from collections import Counter
from dataclasses import replace
import gc, gzip, hashlib, importlib.util, json, os, resource, sys, time
from pathlib import Path
import numpy as np

ROOT=Path.cwd(); R=ROOT/'runs/research'; OUT=Path(sys.argv[1]).resolve()
CORE=R/'mature-replay-20261217a/joint/core.py'
HIGH=R/'ecdet-highres-fullimage-recovery-20261217a/result/1280-clock'
B2=R/'hybrid-qf-b2-guidance-h600-20261218a/result'
PREP=R/'hybrid-qf-b2-guidance-h600-prep-20261218a/prepared'
HIST=R/'highres-fixed-routes-20261218a'
PIN={'core':'59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea',
 'high_meta':'edc026a75d5d50232f797135004ec020df8b3d32d62b1ac807e40edf7ae77e80',
 'high':'39c84f544bc5c82a5525acf2baf90c5bd1353bb3b321e3527a831ede3705530a',
 'b2':'2c8acb79cbd65e509808d20115b5358a24f7b9b311ccce63454a29642c22b9ef',
 'native':'9d60ad066bc1efcd530943975f17bb60c358e74fd1d51e1d46a8f5ed0bf0f783',
 'identity':'f37203a873ba56e7d39203e264711a1b7a88588fa9835d3913b5e5abfed173d0',
 'historical_scores':'1853f5b6bdb326fa346e35f83b6db151d6b9e9587662e9b9e4738f3cd2aadd40',
 'P2E2-reference.npz':'d62dbb4dc0c025e9bf4db583a54d9ca4a842a37a71bdffe32fc29048b4e2aa7f',
 'P13E2-reference.npz':'cc622bc532e6182c3cb150665efe0e69f1e809183868b0e60c6e1c603cc08b73',
 'P2E2-replace_xfinal4.npz':'2dc992ba12a0756c18eeb6e1562a9ca297c10b259db9d35fea2682b82e489618',
 'P13E2-replace_xfinal4.npz':'f6a8a412b9619804856201ba76c90195c5abe943705fea5d6a4ef0b8f7f1debc'}
ARM=('REF','A','B','AB'); WEIGHT={'P2E2':38.5,'P13E2':42.5}; APPROVAL='Sentinel_2adace197ce881918d24c4fef9080f88'


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()


def checked(path,pin):
 assert sha(path)==PIN[pin],('frozen SHA mismatch',pin)
 return path


def read(p):
 with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)


def write(p,x):
 tmp=p.with_name('.'+p.name+'.tmp')
 with (gzip.open(tmp,'wt',compresslevel=2) if p.suffix=='.gz' else tmp.open('w')) as f:
  json.dump(x,f,indent=None if p.suffix=='.gz' else 2,allow_nan=False,default=lambda v:v.tolist());f.write('\n')
 os.replace(tmp,p)
 assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<.5*2**30,'disk bound'


def row(b):return [b.category,*b.xywh,b.confidence]


def box(O,r):
 assert len(r)==6 and int(r[0])==r[0], 'original [cls,cx,cy,w,h,score] schema'
 b=O.Box(int(r[0]),tuple(r[1:5]),float(r[5]));assert O.valid_box(b),'invalid native reserve row'
 return b


def bank_and_menu(O):
 ap=read(checked(HIGH/'metadata.json','high_meta'))
 assert (ap['side'],ap['updates'],ap['model_sha256'])==(1280,7569,'a55e9624558587c19d089e9b077049751460e8c108cc44fe88c70a951eef04ac')
 high=O.take(read(checked(HIGH/'fixed_pool/ecdet-rows.json.gz','high')),thr=.7,minp=.001)
 rec=read(B2/'reserve-receipt.json'); ids=read(checked(PREP/'identity.json','identity'))
 assert (rec['existing'],rec['exported'],rec['native_exact'],rec['learned_head_used'],rec['merged_sha'],rec['parent'])==(371,229,600,False,PIN['b2'],'3bf95f4ecb9bbb246d15d86327c722045d16b6c7e49a269c677162f46303669c')
 assert ids['train_image_overlap']==0 and set(ids['val'])==set(O.stems)==set(high)
 assert len(set(ids['old']))==371 and len(set(ids['missing']))==229 and not(set(ids['old'])&set(ids['missing'])) and set(ids['old'])|set(ids['missing'])==set(O.stems)
 assert len(set(ids['novel']))==145 and set(ids['novel'])<=set(ids['old'])
 data=read(checked(B2/'B2-full-600.json.gz','b2'))
 assert set(data)=={'NATIVE','GUIDANCE'} and set(data['NATIVE'])==set(data['GUIDANCE'])==set(O.stems)
 assert data['NATIVE']==read(checked(PREP/'dense_native.json.gz','native')),'same-parent native archive is not exact'
 counts=Counter(); reserve={}; lineage={}
 for s in O.stems:
  assert len(data['NATIVE'][s])<=100 and len(data['GUIDANCE'][s])<=100
  old={tuple(row(box(O,z))) for z in data['NATIVE'][s]}; geos={z[:5] for z in old}; seen=set(); new=set(); retain=[]; records=[]
  for i,r in enumerate(data['GUIDANCE'][s]):
   b=box(O,r); v=tuple(row(b)); k=v[:5]
   if v in old: counts['guidance_exact_old']+=1;seen.add(v);continue
   if k in geos: counts['same_geometry_rescore']+=1;continue
   assert k not in new,('frozen original protocol: same-class duplicate novel row',s,i)
   new.add(k);retain.append(b);records.append((i,v))
  counts['native_rows_absent_from_guidance']+=len(old-seen);counts['new_box_rows']+=len(retain);counts['active_images']+=bool(retain)
  counts['active_old_h371']+=bool(retain) and s in ids['old']
  reserve[s]=retain;lineage[s]=records
 assert counts['new_box_rows']>0
 write(OUT/'strict-reserve.json.gz',{'b2_sha256':PIN['b2'],'rows':lineage})
 print('TRUE_CACHE_AND_MENU',dict(counts),flush=True)
 return high,reserve,dict(counts)


def replay_pool(O,name,high,reserve):
 assert len(O.labels)==25 and len(set(O.labels))==25
 O.switch(name); w=O.ww.tolist(); assert sum(w)==WEIGHT[name] and w[O.ix['XFinal']]==4. and w[O.ix['ECDet']]==2.
 pp={a:{} for a in ARM}
 for i,s in enumerate(O.stems,1):
  fixed=[ds[s] for _,ds,_ in O.streams]; ws=[fixed[O.ix[k]] for k in ('R6','R7')]
  def assemble(p,weights):
   f=O.fuse(p,.75,weights)
   pool,k=O.make_pool(f,O.c4[s],O.best[s],sum(weights),O.cfg['best_weight'])
   credit=np.clip(O.heads[O.fold[s]].predict(O.pool_features(pool,*ws,k,'TransferExpanded')),.001,1.)
   out=O.submit(O.nms([replace(b,confidence=float(np.sqrt(b.confidence*q))) for b,q in zip(pool,credit)],.90),0)
   assert len(out)<=100 and all(O.valid_box(b) for b in out)
   return out
  ref=assemble(fixed,w)
  assert ref==O.refs[name][s],('frozen REF row mismatch',name,s,i)
  p=fixed.copy();p[O.ix['XFinal']]=high[s]
  a=assemble(p,w)
  b,ab=(assemble(x+[reserve[s]],w+[2.]) for x in (fixed,p)) if reserve[s] else (ref,a)
  for k,z in zip(ARM,(ref,a,b,ab)): pp[k][s]=z
  if i%50==0:
   O.memcheck();print('REFERENCE_AND_ARMS',name,i,'cpu',round(time.process_time(),2),flush=True)
 p=OUT/f'{name}-sealed.json.gz'
 write(p,{k:{s:[row(b) for b in r] for s,r in v.items()} for k,v in pp.items()})
 print('POINTWISE_REFERENCE_VERIFIED_AND_SEALED',name,len(O.stems),sha(p),flush=True)
 return sha(p)


def score(O,seals,counts):
 hist=read(checked(HIST/'complete.json','historical_scores'))['pools']
 S,gt,weights,cnt,keys=O.evaluation() # no access prior to both pools' stem-wise REF pass and sealed predictions
 assert len(O.stems)==600 and int(cnt.sum())==4028 and all(set(s)==set(O.stems) for s in (gt,O.refs['P2E2'],O.refs['P13E2']))
 results={}
 for name in WEIGHT:
  p=OUT/f'{name}-sealed.json.gz'; assert sha(p)==seals[name]
  d=read(p); assert list(d)==list(ARM) and all(set(x)==set(O.stems) for x in d.values())
  ev={k:S.assess_arm(O.E.unpack(d[k]),gt,O.stems,weights,cnt,keys,None,k) for k in ARM}
  for k,f in [('REF','reference'),('A','replace_xfinal4')]:
   fn=f'{name}-{f}.npz'
   with np.load(checked(HIST/fn,fn),allow_pickle=False) as prior:
    assert list(prior['stems'])==O.stems
    for field in ('ap','winners','per_class','lengths'):
     assert np.array_equal(ev[k][field],prior[field]),('historical score ledger exact check',name,k,field)
     ev[k][field]=prior[field].copy()
   frozen=hist[name]['ref'] if k=='REF' else hist[name]['arms']['replace_xfinal4']
   assert np.array_equal(ev[k]['ap'][0],frozen['ap']),('pre-existing metric anchor shift',name,k)
  ap={k:v['ap'] for k,v in ev.items()}; wins={k:v['winners']>=0 for k,v in ev.items()}
  r,a,b,ab=map(wins.__getitem__,ARM)
  def spread(x):
   return {'delta':x[0],'ci95':np.quantile(x[1:601],[.025,.975],axis=0),'folds':x[601:606]}
  d={f'{x}-{y}':spread(ap[x]-ap[y]) for x,y in [('A','REF'),('B','REF'),('AB','REF'),('AB','A'),('AB','B')]}
  d['D']=spread(ap['AB']-np.maximum.reduce([ap['REF'],ap['A'],ap['B']]))
  d['I']=spread(ap['AB']-ap['A']-ap['B']+ap['REF'])
  results[name]={'exact_REF':600,'historical_A_and_REF_ledgers_exact':True,'weights':{'REF_A':WEIGHT[name],'B_AB_when_reserve':WEIGHT[name]+2.},
   'AP_labels':S.META,'scores':{k:{'official':v['ap'][0],'per_class_mAP':v['per_class'].mean(1),'rows':int(v['lengths'].sum())} for k,v in ev.items()},
   'contrasts':d,'strict':{k:{'new':(v&~r).sum(0),'lost':(r&~v).sum(0)} for k,v in wins.items() if k!='REF'},
   'extra_match_evidence':{'A_not_B':(a&~b&~r).sum(0),'B_not_A':(b&~a&~r).sum(0),
     'AB_keep_A_not_B':(ab&a&~b&~r).sum(0),'AB_keep_B_not_A':(ab&b&~a&~r).sum(0),'AB_neither':(ab&~a&~b&~r).sum(0)},
   'by_class_ab_vs_best_single':(ev['AB']['per_class']-ev[max(('REF','A','B'),key=lambda k:ap[k][0,0])]['per_class']).mean(1)}
  np.savez_compressed(OUT/f'{name}-formal.npz',stems=O.stems,**{k+'_'+n:v[n] for k,v in ev.items() for n in ('ap','winners','per_class','lengths')})
  print('FORMAL_POOL_COMPLETE',name,'all_mAP',[float(ap[k][0,0]) for k in ARM],flush=True)
  del d,ev,ap,wins;gc.collect()
 return results


def run(start,cpu):
 assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6},'CPU-only exact mature site'
 spec=importlib.util.spec_from_file_location('mature_canonical_h600',checked(CORE,'core')); O=importlib.util.module_from_spec(spec);spec.loader.exec_module(O)
 high,reserve,counts=bank_and_menu(O)
 seals={name:replay_pool(O,name,high,reserve) for name in WEIGHT}
 write(OUT/'arm-seal.json',dict(approved=APPROVAL,scope='H600 full; no Test1000',input_pins=PIN,seals=seals,counts=counts))
 del high,reserve;gc.collect()
 results=score(O,seals,counts)
 write(OUT/'result.json',dict(outcome='FORMAL_COMPLETE',authority=APPROVAL,scope='same H600 600 images / 364 scenes / 4028 GT, matured S0; not two independent datasets',
   guide='same-parent true original NATIVE vs archived GUIDANCE exact geometry keys; independent +2 only for actual novel rows; no Dense native stream',
   candidates=counts,pools=results,prediction_seals=seals,code_sha256=sha(Path(__file__)),cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-start,
   peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_s=0,Test1000_read=False,training=False,fit=False,production=False))
 print('FORMAL_COMPLETE',flush=True)


if __name__=='__main__':
 t=time.monotonic();c=time.process_time()
 try: run(t,c)
 except Exception as e:
  write(OUT/'failure.json',{'outcome':'ENGINEERING_STOP','exception':str(e),'labels_gate_ready':(OUT/'arm-seal.json').exists(),'cpu_s':time.process_time()-c,'wall_s':time.monotonic()-t});raise
