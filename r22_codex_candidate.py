"""Evaluate one new H600 export against fixed V10, CPU only; never read Test1000."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse, json, tempfile
from pathlib import Path
import r14_astra_research as R
import r15_score as P
import r18_score as C
from postproc_eval import fuse,submit

p=argparse.ArgumentParser();p.add_argument('--candidate-dir',type=Path,required=True);p.add_argument('--kind',choices=('cascade','deimv2'),required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,help='Optional local Cascade checkpoint for independent hash verification');a=p.parse_args()
d=R.load(); report=R.read(a.candidate_dir/'report.json')
if a.kind=='cascade':
 if a.checkpoint is not None and R.sha(a.checkpoint)!=report['checkpoint_sha256']: raise ValueError('checkpoint SHA mismatch')
 with tempfile.TemporaryDirectory() as tmp:
  folder=Path(tmp)
  for name in ('candidates.json.gz','native-final.json.gz','fusion-candidates.json.gz'): (folder/name).symlink_to((a.candidate_dir/name).resolve())
  local_report={k:v for k,v in report.items() if k not in ('checkpoint_path','checkpoint')}
  if a.checkpoint is not None: local_report['checkpoint_path']=str(a.checkpoint.resolve())
  (folder/'report.json').write_text(json.dumps(local_report))
  _,allbanks,validation=C.validate_candidate_dir(folder,d['stems'])
 assert validation['fusion_eligible']; new=allbanks['fusion']; method='native .50 NMS; no additional NMS'
else:
 assert P.eligibility(report)['fusion_eligible']; assert report['training_images']==1400 and not report.get('h600_training_overlap'); assert report['candidate_sha256']==R.sha(a.candidate_dir/'candidates.json.gz'); new=P.read_candidate_rows(a.candidate_dir/'candidates.json.gz',d['stems']); new={s:R.nms(new[s],.7) for s in d['stems']}; method='class NMS .70'
source=Path('runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/best'); base_report=R.read(source/'report.json'); assert R.sha(source/'candidates.json.gz')==base_report['candidate_sha256']; d['banks']['W']=P.read_candidate_rows(source/'candidates.json.gz',d['stems']); names,ws=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); names+=['W'];ws+=[4]
banks={n:({s:R.nms(d['banks'][n][s],.7) for s in d['stems']} if n in ('F','W') else d['banks'][n]) for n in names}
base={s:submit(fuse([banks[n][s] for n in names],.75,ws),0) for s in d['stems']}; saved=R.unpack(R.read('runs/val/mmd-r22-codex/predictions/V10.json.gz')); assert base==saved
out={s:submit(fuse([*[banks[n][s] for n in names],new[s]],.75,[*ws,2]),0) for s in d['stems']}
a.output.mkdir(parents=True,exist_ok=False); R.cache(a.output/'prediction.json.gz',out); metrics=R.metrics(d['truth'],out); R.save(a.output/'report.json',{'experiment':'V10_add_new_w2','kind':a.kind,'candidate_report':str(a.candidate_dir/'report.json'),'candidate_report_sha256':R.sha(a.candidate_dir/'report.json'),'candidate_sha256':report['candidate_sha256'],'checkpoint_sha256':report['checkpoint_sha256'],'checkpoint_hash_source': ('local checkpoint' if a.checkpoint else 'export report only'), 'preprocess':method,'weights':ws+[2],'wbf_iou':.75,'base_box_parity':True,'metrics':metrics,'delta_pp':100*(metrics['mAP50-95']-R.metrics(d['truth'],base)['mAP50-95']),'prediction_sha256':R.sha(a.output/'prediction.json.gz'),'script_sha256':R.sha(__file__)})
print('completed',metrics['mAP50-95'])
