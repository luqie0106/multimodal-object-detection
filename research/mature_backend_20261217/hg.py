import sys,os,time,json,gzip
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'kiro-hg1-next-20261213a'))
from shared import *
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.sched_getaffinity(0)=={7}
export=out.parent/'irx-r12-20261213a/train/final_export'
identity=P.read(export/'final_ema_h600_score.json')
irxf=export/'final_ema_h600_nms70_top100.json'
assert C.sha(irxf)==identity['nms_sha256'] and identity['full_h600']
irx=E.unpack(P.read(irxf)['rows'])
assert set(irx)==set(stems) and sum(map(len,irx.values()))==60000
weights=C.scene_draws(stems,scene,600,20261207)
results={'source':str(irxf),'sha256':identity['nms_sha256'],'sam_score_sha':prev['reference']['score_bank_sha256'],'hedge_sha':C.sha(H.__file__),'pools':{}}
for p in names:
 t0=time.process_time()
 prim,ev=reference(p); old=prev['sources'][p]['arms']
 alts={'sam':hgroup(prim,ev),'irx':hgroup(prim,ev,irx)}
 bank=results['pools'][p]={}
 sealed={}
 for arm,src in [('HS',['sam']),('HI',['irx']),('HSI',['sam','irx'])]:
  pred,flag,counts=H.build(prim,alts,src,dims,stems,.03,.5,.995)
  assert max(map(len,pred.values()))<=100
  sealed[arm]=(pred,flag,counts)
 with gzip.open(out/(p+'-hedges.json.gz'),'xt',compresslevel=1) as f:
  json.dump({k:{s:[[b.category,*b.xywh,float(b.confidence),int(h)] for b,h in zip(banks[s],tags[s])] for s in stems} for k,(banks,tags,_) in sealed.items()},f,separators=(',',':'))
 for arm,(pred,flag,counts) in sealed.items():
  m,table,_=V.score_table(truth,dims,stems,pred,weights)
  if arm=='HS':
   assert all(m[k]==old['HS']['metrics'][k] for k in H.KEYS+('by_iou',))
   assert all(old['HS']['counts'][k]==v for k,v in counts.items())
   hs,hm,ht=pred,m,table; hit=H.accounting(truth,hs,flag,stems)
  extra,swaps=H.accounting(truth,pred,flag,stems,hit)
  vs={k:(m['mAP50-95']-v['metrics']['mAP50-95'])*100 for k,v in old.items() if k in ('HS','HE','HSE','REF')}
  bank[arm]=dict(counts=counts,metrics={k:m[k] for k in (*H.KEYS,'by_iou','per_class')},vs_HS=V.paired(table,ht),relative_pp=vs,
   fold_delta_pp=B.fold_deltas(E,truth,stems,fold,pred,hs) if arm!='HS' else None,hedge_tp=extra,turnover=swaps,cpu_cumulative=time.process_time()-t0)
  print(p,arm,m['mAP50-95']*100,vs,bank[arm]['vs_HS']['mAP50-95'],counts,time.process_time(),flush=True)
 C.write_json(out/('result-'+p+'-hedges.json'),results)
