"""New CPU-only YOLO26 vs R45 strong-pool coverage, reusing cached stage IoUs.

No AP recomputation, WBF, model fitting, inference, or Test1000 reads.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,gzip,hashlib,json,socket,sys,time
from pathlib import Path
import numpy as np
ROOT=Path('/home/luqie/projects/mmd');sys.path.insert(0,str(ROOT))
sys.path.insert(1,str(ROOT/'runs/ops/spatial-edge-20261207/inputs/source'))

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def main(out):
 assert sys.platform=='linux' and socket.gethostname()=='luqie-TX-linux'
 out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 import r15_score as P
 import r38_r39_evaluate as E
 from e05_competition_eval import CLASSES,validation_images
 from postproc_eval import submit
 spec=P.read(ROOT/'mmd_r38_r39_v16.json')
 stems=[p.stem for p in validation_images(E.checked(ROOT,spec['manifest']),ROOT)]
 truth,dims=E.truth_inputs(ROOT,spec,stems)
 folds=P.read(E.checked(ROOT,spec['folds']))['folds'];scene={r['stem']:r['scene'] for f in folds for r in f}
 ypath=ROOT/'runs/val/mmd-r8-night/job-20261126-180528/yolo26-candidates/candidates.json.gz'
 yr=P.read(ypath.parent/'report.json')
 assert sha(ypath)==yr['candidate_sha256']=='12079ee102a06f12a842e3c9c30dd196e9f847c22c5e657d347302b79aabe6ef'
 assert yr['classes']==list(CLASSES) and yr['images']==600 and not yr['preview']
 ybank=P.read_candidate_rows(ypath,stems,max_rows=1000)
 ybank={s:submit(ybank[s],0) for s in stems} # cached exporter already applied NMS70
 yq={s:E.quality(truth[s],ybank[s]) for s in stems}
 report={'scope':'H600 historically reused no-Full proxy, descriptive GT-wise coverage not AP or one-to-one recall',
         'yolo_candidate_sha256':sha(ypath),'yolo_checkpoint_sha256':yr['checkpoint_sha256'],'versions':{},'no_inference':True,'no_fitting':True,'no_AP_recomputation':True,'script_sha256':sha(Path(__file__))}
 raw_rows=[]
 for version in ('V35','V36','V37','V38'):
  folder=ROOT/'runs/ops/r45-strong-pool-20261207/attempt-01/results'/version/'R45Best'
  result=P.read(folder/'result.json');ex=P.read(folder/'exit_code.json')
  assert ex['exit_code']==0 and ex['result_sha256']==sha(folder/'result.json')
  assert result['prediction_sha256']==sha(folder/'predictions.json.gz')
  stages=folder/'stage_gt_quality.jsonl.gz'
  with gzip.open(stages,'rt') as f:cached={r['stem']:r for r in map(json.loads,f)}
  assert set(cached)==set(stems)
  rows=[]
  for s in stems:
   row=cached[s];assert row['gt_classes']==[b.category for b in truth[s]]
   for j,b in enumerate(truth[s]):
    r={'version':version,'stem':s,'gt_index':j,'scene':scene[s],'class':b.category,
       'size_sqrt_px':float(np.sqrt(b.xywh[2]*dims[s][0]*b.xywh[3]*dims[s][1])),
       'final_iou':row['quality']['top100_added'][j],
       'input_union_iou':max(row['old_input_union'][j],row['r45_raw'][j]),'yolo_iou':float(yq[s][j])}
    rows.append(r)
  data={}
  for threshold in (.5,.75,.9,.95):
   misses=[r for r in rows if r['final_iou']<threshold]
   lost=[r for r in misses if r['input_union_iou']>=threshold]
   absent=[r for r in misses if r['input_union_iou']<threshold]
   rescued=[r for r in absent if r['yolo_iou']>=threshold]
   unique=[r for r in misses if r['yolo_iou']>=threshold]
   byclass={CLASSES[c]:{'gt':sum(r['class']==c for r in rows),'final_missed':sum(r['class']==c for r in misses),
     'present_in_input_but_lost':sum(r['class']==c for r in lost),'absent_from_input':sum(r['class']==c for r in absent),
     'yolo_novel_vs_input':sum(r['class']==c for r in rescued)} for c in range(12)}
   data[str(threshold)]={'gt':len(rows),'final_missed':len(misses),'present_in_input_but_lost':len(lost),'absent_from_input':len(absent),
     'yolo_covers_final_misses':len(unique),'yolo_novel_vs_input':len(rescued),'novel_scenes':len(set(r['scene'] for r in rescued)),
     'absent_by_size':{name:sum(test(r['size_sqrt_px']) for r in absent) for name,test in [('small',lambda v:v<32),('medium',lambda v:32<=v<96),('large',lambda v:v>=96)]},'per_class':byclass}
  report['versions'][version]={'stored_map':result['metrics']['mAP50-95'],'result_sha256':sha(folder/'result.json'),
    'prediction_sha256':result['prediction_sha256'],'stage_quality_sha256':sha(stages),'thresholds':data}
  raw_rows+=rows
 with gzip.open(out/'gt_inventory.json.gz','wt') as f:json.dump(raw_rows,f)
 report['seconds']=time.monotonic()-start;report['inventory_sha256']=sha(out/'gt_inventory.json.gz')
 (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 (out/'complete.json').write_text(json.dumps({'exit_code':0,'report_sha256':sha(out/'report.json'),'seconds':report['seconds']},indent=2)+'\n')
 print(json.dumps({'seconds':report['seconds'],'versions':{v:{t:{k:x for k,x in r.items() if k not in ('per_class','absent_by_size')} for t,r in q['thresholds'].items()} for v,q in report['versions'].items()}}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
