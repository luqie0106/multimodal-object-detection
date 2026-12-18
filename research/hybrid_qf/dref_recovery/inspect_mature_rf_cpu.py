import gzip,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
t=time.monotonic();c=time.process_time()
import torch
from rfdetr.config import RFDETRMediumConfig,TrainConfig
from rfdetr.training import RFDETRDataModule
from r12_rf_export_recovery import convert_detections
torch.set_num_threads(1);torch.set_num_interop_threads(1)
b=Path('runs/val/mmd-r12-rf-native/job-20261128-210723/result')
p=Path('runs/val/mmd-r12-rf-parity/job-20261128-205929/result')
a=json.loads((p/'audit.json').read_bytes())
r=json.loads((b/'report.json').read_bytes())
M=RFDETRMediumConfig(**{**r['model_config'],'device':'cpu'})
data=Path('runs/data/mmd-r12-rf').resolve()
C=TrainConfig(**{**r['train_config'],'dataset_dir':str(data),'num_workers':0,'eval_batch_size':1})
d=RFDETRDataModule(M,C);d.setup('validate')
loader=d.val_dataloader(); ds=loader.dataset
slot=M.model_dump(mode='json')
diff={k:(slot[k],v) for k,v in r['model_config'].items() if k!='device' and slot[k]!=v}
img=json.loads((data/'valid/_annotations.coco.json').read_bytes())['images']
by={Path(x['file_name']).stem:int(x['id']) for x in img}
rows=json.loads(gzip.decompress((b/'candidates.json.gz').read_bytes()))
checks=[]
for stem in r['reused_images']:
 f=p/f'{stem}-native_amp-input.pt'; q=p/f'{stem}-native_amp-post.pt'
 for v in (f,q):
  assert hashlib.sha256(v.read_bytes()).hexdigest()==a['artifact_sha256'][v.name]
 inp=torch.load(f,map_location='cpu',weights_only=True)
 assert len(inp['model_inputs'])==1
 o=inp['model_inputs'][0]
 j=ds.ids.index(by[stem]); n,gt=loader.collate_fn([ds[j]])
 assert int(gt[0]['image_id'])==by[stem]
 x,z=n.decompose()
 post=torch.load(q,map_location='cpu',weights_only=True)
 wh=list(map(int,gt[0]['orig_size']))
 det=SimpleNamespace(xyxy=post['boxes'].float().tolist(),confidence=post['scores'].float().tolist(),class_id=post['labels'].tolist())
 projected=[[u.category,*u.xywh,u.confidence] for u in convert_detections(det,wh[1],wh[0])]
 hist=[list(y) for y in rows[stem]]
 unordered=sum((Counter(map(tuple,hist))&Counter(map(tuple,projected))).values())
 checks.append(dict(loader_idx=j,shape=list(x.shape),old_shape=list(o['tensor'].shape),tensor=torch.equal(x,o['tensor']),
   max_abs=float((x-o['tensor']).abs().max()) if x.shape==o['tensor'].shape else None,
   mask=torch.equal(z,o['mask']) if z is not None and o['mask'] is not None else z is o['mask'],
   no_padding=(n.no_padding,o['no_padding']),old_amp=(o['autocast_enabled'],o['autocast_dtype']),
   original_size=wh,post_to_archive_ordered=hist==projected,post_to_archive_unordered=unordered,candidates=len(hist)))
pkg=Path('.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages')
orig=json.loads(Path('mmd_r12_rf_source.json').read_bytes())
same={}
for src,expected in orig['normalized_sha256'].items():
 got=hashlib.sha256(((pkg/src).read_text(encoding='utf8').rstrip()+'\n').encode()).hexdigest()
 same[src]=got==expected
print(json.dumps(dict(checks=checks,cfg_probe_diff=diff,saved_runtime=a['runtime'], current_runtime=dict(float32_matmul_precision=torch.get_float32_matmul_precision(),
  tf32_matmul=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32),
  native_filedigests=same,cuda=torch.cuda.is_initialized(),cpu_seconds=time.process_time()-c,wall_seconds=time.monotonic()-t)))
