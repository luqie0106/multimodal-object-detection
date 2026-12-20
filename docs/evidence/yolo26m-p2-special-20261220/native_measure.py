import gzip, hashlib, json, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path.cwd()))
import e05_competition_eval as E
r=Path('runs/research/astra-round7-yolo26m-p2-stock-e40-20261220a')
out=Path(sys.argv[1])
start=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def read(p): return json.loads(p.read_text())
def seal(n,data):
 p=out/n;t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n');t.replace(p);return sha(p)
def gz(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def box(x):
 assert x[0]==int(x[0])
 b=E.Box(int(x[0]),tuple(x[1:5]),x[5] if len(x)>5 else 1.)
 return b
assert sha(Path(E.__file__))=='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
manifest=Path('.e02-split/multimodal_val_30.txt')
if not manifest.exists():
 for p in Path('.').glob('**/multimodal_val_30.txt'):
  if p.is_file() and p.stat().st_size<300000 and sha(p)=='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa':
   manifest=p;break
assert sha(manifest)=='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa',manifest
expected=[Path(s.strip().replace('\\','/')).stem for s in manifest.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
assert len(expected)==len(set(expected))==600
banks={};source={};images={};dims={}
dim_file=Path('runs/val/mmd-r9b/joint-v1/dimensions.json')
assert sha(dim_file)=='28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662f7a4ea9656bf74188'
fixed_dims=read(dim_file);assert set(fixed_dims)==set(expected)
queue=read(Path('runs/ops/training-queue/state.json'))
cfg={
 'p2_e20':(95875,'a0339c8855a267c0e0df8af0d85071f1c263222fea97d8745d70710c8a448076','ab5c8267ea50ea37c4e2be980db3837a096e64d56daa836739e88f7c873c7913'),
 'stock_e20':(82182,'7322ce2c3c9e1adc5805cc458cc471d2700863aac751b96e9cff2bee19740620','803a0e3d6bd1fe6d3065e42002a4a81c087da4149609d8877bb11c9fe16467d9'),
 'p2_e40':(54962,'b1450a96e98b1474ee7b6c67ed4e8d97bdd27629540877c2b329824dcc6a9259','0c00485406df024342d2b371f516eae4f4994df0cb7dc59d01bf04500ffb55f1'),
 'stock_e40':(50490,'735a8f02db4ea8dc79ca7647fcf08cfc9ed2533312ef7ed19507c792361354be','df90891860733d951ff2876158d0b515fadf0a8353f1125e7bba71736d06ee04')}
for k,(count,digest,chk) in cfg.items():
 arm,epoch=k.split('_');d=r/'h600'/arm/epoch
 n=r/f'native-terminal-{arm}.json';t=read(n)
 assert t['outcome']=='COMPLETE_REAL_YOLO26M_E40_WITH_INDEPENDENT_H600_OUTCOMES' and t['verified_gpu_release'] is True and t['arm']==arm
 export=[e for e in t['phase_records'] if e['phase']=='export' and e['epoch']==int(epoch[1:])]
 assert len(export)==1 and export[0]['driver_released']['compute_apps']=='' and export[0]['service_released']['ActiveState']=='inactive' and export[0]['service_released']['MainPID']=='0' and export[0]['exit_code']==0
 row_num={'p2':238,'stock':239}[arm]; row=queue['tasks'][row_num-1]
 qspec=read(r/('fifo-spec-p2.json' if arm=='p2' else 'fifo-spec-stock-actual.json'))
 assert row['status']=='done' and row['spec']['id']==qspec['id'],(arm,row['status'])
 proof=r/'arms'/arm/f"epoch-{int(epoch[1:]):03d}-native.pt.verified.json"
 whole=r/'arms'/arm/f"epoch-{int(epoch[1:]):03d}.pt.verified.json"
 pv=read(proof);wh=read(whole)
 assert pv['sha256']==chk and pv['parent_sha256']==wh['sha256']
 assert pv['outcome']=='INDEPENDENT_Y26M_FORMAL_NATIVE_READBACK_PASS'
 print(k,'native terminal',t.get('outcome'),flush=True)
 rec=d/'receipt.json';p=d/'candidates.jsonl.gz';rr=read(rec)
 assert export[0]['candidate_receipt_sha256']==sha(rec)
 assert rr['image_count']==600 and rr['candidate_count']==count and rr['candidate_sha256']==sha(p)==digest
 assert rr['arm']==arm and rr['epoch']==int(epoch[1:]) and rr['checkpoint_sha256']==chk and rr['readback_sha256']==sha(proof)
 assert rr['read_labels'] is False and rr['wrote_labels'] is False and rr['scored'] is False and rr['split_sha256']==sha(manifest)
 assert rr['strides']==([4,8,16,32] if arm=='p2' else [8,16,32]) and rr['config_sha256']==pv['config_sha256']==wh['config_sha256']==sha(r/f'config-{arm}.json')
 assert rr['outcome']=='H600_NATIVE_E2E_CANDIDATES_COMPLETE'
 with gzip.open(p,'rt') as f: lot=[json.loads(l) for l in f]
 print(k,'keys',list(lot[0]),flush=True)
 def get(z,*opts):
  for o in opts:
   if o in z:return z[o]
  raise ValueError((opts,list(z)))
 ss=[Path(str(get(z,'stem','image_id','image','id','key'))).stem for z in lot]
 assert ss==expected,(ss[:3],expected[:3])
 im=[get(z,'image_sha256','rgb_sha256','sha256','visible_sha256') for z in lot]
 assert all(len(s)==64 for s in im)
 if images: assert list(images.values())[0]==im
 images[k]=im
 try:
  for z,s in zip(lot,ss):
   size_pair=(get(z,'width','w','orig_width'),get(z,'height','h','orig_height'))
   assert list(size_pair)==fixed_dims[s] and (s not in dims or dims[s]==size_pair);dims[s]=size_pair
 except ValueError as e:
  raise ValueError('export dimensions missing') from e
 bank={s:[box(x) for x in get(z,'rows','candidates','boxes','predictions')] for s,z in zip(ss,lot)}
 assert sum(map(len,bank.values()))==count and max(map(len,bank.values()))<=300
 assert all(E.valid_box(b) and b.confidence>=.001 for rows in bank.values() for b in rows)
 assert all(E.top_predictions(rows)==rows[:100] for rows in bank.values())
 banks[k]=bank
 source[k]={'rows':count,'candidate_path':str(p),'candidate_sha256':digest,'export_receipt_sha256':sha(rec),'terminal_sha256':sha(n),'checkpoint_sha256':chk,'available':len(bank),'queue_row':row_num,'checkpoint_verified_receipt_sha256':sha(proof),'full_checkpoint_sha256':wh['sha256'],'full_checkpoint_verified_receipt_sha256':sha(whole)}
orig=r/'h600-score/p2-e20/score-result.json'; assert sha(orig)=='7ac0093c212190a7ce73561490158e0a05aa50ced864a6bc13aa97ec4c1f2d1e'; ori=read(orig);source['original_p2_e20_score']={'path':str(orig),'sha256':sha(orig)}
pres=seal('pre-label-seal.json',{'state':'FOUR_FROZEN_NATIVE_BANKS_BEFORE_TRUTH','same_image_sha_each':True,'source':source,'manifest_path':str(manifest),'manifest_sha256':sha(manifest),'scorer_sha256':sha(Path(E.__file__)),'labels_read':False,'top100':'stable E05'})
truth_file=Path('runs/val/mmd-r9b/joint-v1/truth.json.gz')
assert sha(truth_file)=='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
tr=gz(truth_file)['truth'];assert set(tr)==set(expected)
truth={s:[box(x) for x in tr[s]] for s in expected}
assert sum(map(len,truth.values()))==4028
def metric(z):
 if 'mAP50-95' in z and 'by_iou' in z: return z
 for q in z.values():
  if isinstance(q,dict):
   try:return metric(q)
   except LookupError:pass
 raise LookupError(z.keys())
scores={'p2_e20':metric(ori)}
for k in banks:
 if k!='p2_e20':
  scores[k]=E.score_competition(truth,banks[k]);print(k,scores[k]['mAP50-95'],flush=True)
score_sha=seal('scores.json',{'scores':scores,'source':source,'truth_sha256':sha(truth_file),'pre_label_sha256':pres})
th=np.array(E.IOU_THRESHOLDS)
def masks(bank):
 pre=[]; top=[]; won=[]
 for s,gt in truth.items():
  a=np.zeros((len(gt),10),bool);b=a.copy();c=a.copy()
  for category in range(12):
   ix=[i for i,g in enumerate(gt) if g.category==category]
   if not ix:continue
   target=[gt[i].xyxy for i in ix]
   aa=[p for p in bank[s] if p.category==category]
   bb=[p for p in E.top_predictions(bank[s]) if p.category==category]
   for pred,mask in ((aa,a),(bb,b)):
    if pred:
     ov=np.array([[E.iou(p.xyxy,g) for g in target] for p in pred])
     mask[ix]=ov.max(axis=0)[:,None]>=th
     if mask is b:
      order=np.argsort(-ov,axis=1,kind='stable')
      for j,t in enumerate(th):
       used=set()
       for row,choices in zip(ov,order):
        for y in choices:
         if row[y]<t:break
         if y not in used:
          c[ix[y],j]=True;used.add(y);break
  pre.append(a);top.append(b);won.append(c)
 return np.concatenate(pre),np.concatenate(top),np.concatenate(won)
flat_stems=np.array([s for s,gt in truth.items() for g in gt])
flat_index=np.array([i for gt in truth.values() for i,g in enumerate(gt)])
classes=np.array([g.category for gt in truth.values() for g in gt]);gtxywh=np.array([g.xywh for gt in truth.values() for g in gt])
arr={'stems':flat_stems,'gt_index':flat_index,'class_id':classes,'thresholds':th}
for k,bank in banks.items():
 for tag,m in zip(('proposal','top100','matched'),masks(bank)):
  arr[f'{k}_{tag}']=m
wh=np.array([fixed_dims[s] for s in flat_stems])
small=1024*np.sqrt(gtxywh[:,2]*gtxywh[:,3]*wh[:,0]*wh[:,1])/np.max(wh,axis=1)<32
arr['small_letterbox_equiv_1024']=small
summary={}
for ep in ('e20','e40'):
 summary[ep]={}
 for k in ('proposal','top100','matched'):
  a=arr[f'p2_{ep}_{k}'];b=arr[f'stock_{ep}_{k}']
  by={'common':a&b,'p2_only':a&~b,'stock_only':b&~a,'either':a|b,
      'p2':a,'stock':b}
  summary[ep][k]={kk:{'all':mask.sum(axis=0).tolist(),'small':mask[small,:].sum(axis=0).tolist(),'classes':{E.CLASSES[i]:mask[classes==i,:].sum(axis=0).tolist() for i in range(12)}} for kk,mask in by.items()}
f=out/'gt-mask.npz';tmp=out/'gt-mask.tmp.npz';np.savez_compressed(tmp,**arr);tmp.replace(f)
seal('complete.json',{'outcome':'COMPLETE_FOUR_ARM_NATIVE_H600_E05_WITH_COVERAGE_AND_GREEDY_MATCH','scores_sha256':score_sha,'gt_mask_sha256':sha(f),'pre_label_seal_sha256':pres,'truth_sha256':sha(truth_file),'gt_count':len(flat_stems),'small_count':int(small.sum()),'summary':summary,'wall_seconds':time.monotonic()-start,'gpu':False,'mature_pool_fusion_scored':False})
