"""Paired full-scale Cascade R-CNN C26: remeasure vs stale proposal features.
Feature sampling is changed only, evolved proposal geometry/stage heads/postprocessing unchanged.
"""
from pathlib import Path
import os,sys,json,gzip,hashlib,time,types,resource
ROOT=Path.home()/'projects/mmd';OUT=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/cascade'
assert Path.cwd()==ROOT and os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(ROOT)); import r18_cascade as R
sys.path.insert(0,str(ROOT/'runs/research/astra-codino-prep-20261217a/v1/py'))
import numpy as np,cv2
W=ROOT/'runs/ops/r18-jobs/r18-night-01/cascade-train/validation-epoch026.pth'
PIN='7249e831df7f7ec6f7bed714cf7e3be0abae96d317967616ee4526255780147f'
def grab():
 torch=R.runtime();m,cfg=R.build_model('cpu',cpu_probe=False)
 assert R.sha(W)==PIN; z=torch.load(W,map_location='cpu',weights_only=False,mmap=True);check=z['identity']
 assert z['epoch']==26 and check['source_commit']==R.read(R.REGISTRY)['commit']
 status=m.load_state_dict(z['model'],strict=True); assert not status.missing_keys and not status.unexpected_keys
 return m.eval(),check
def input_for(fn):
 from mmcv.transforms import Compose
 # Semantic derivative of old inference transform, no annotations loaded. Rescale and packing untouched.
 pipe=Compose([dict(type='LoadImageFromFile'),dict(type='Resize',scale=(1920,1024),keep_ratio=True),dict(type='PackDetInputs')])
 from mmengine.dataset import pseudo_collate
 row=pipe(dict(img_path=str(ROOT/'datasets/Train2000/visible'/fn),img_id=1));return pseudo_collate([row])
def pack(r,s,roi):
 from mmdet.models.layers import multiclass_nms
 from mmengine.structures import InstanceData
 b,l=multiclass_nms(r.bboxes,r.scores,.001,dict(type='nms',iou_threshold=.5),1000)
 return R.rows(InstanceData(bboxes=b[:,:4],scores=b[:,4],labels=l),s.ori_shape)
def run():
 import torch
 from mmdet.structures.bbox import bbox2roi
 from mmengine.structures import InstanceData
 t0=time.monotonic();torch.set_num_threads(1);m,info=grab();print('restored full model',flush=True)
 d=json.loads((ROOT/'runs/data/mmd-r11-coco/train.json').read_bytes())
 first=R.read(W.with_suffix('')/'report.json')['image_stems'][0]
 ref=ROOT/'runs/ops/r18-jobs/r18-night-01/cascade-train/validation-epoch026/fusion-candidates.json.gz'
 assert R.sha(ref)=='a76a587e4835723a5b49b527ba65d09e676bdbe2cb70a29da2fcf007d2724485';old=json.loads(gzip.decompress(ref.read_bytes()))[first]
 ids={Path(r['file_name']).stem:r['file_name'] for r in d['images']}
 sc=json.loads((ROOT/'runs/val/mmd-r4a-scene-reviewed.json').read_bytes())['scene_groups']
 seen=set();ss=[]
 for k in sorted(ids,key=lambda s:hashlib.sha256(('cascade-view46|'+s).encode()).digest()):
  if sc[k] not in seen:seen.add(sc[k]);ss.append(k)
  if len(ss)==24:break
 assert first not in ids;valid=list((ROOT/'datasets/Train2000/visible').glob(first+'.*'));assert len(valid)==1
 calls=[valid[0].name]+[ids[k] for k in ss];roi=m.roi_head;records=[];leaves=OUT/'native';leaves.mkdir(exist_ok=True)
 with torch.inference_mode():
  for ii,fn in enumerate(calls):
   stem=Path(fn).stem;se=leaves/(stem+'.json.gz')
   if se.exists():continue
   t=time.monotonic();batch=m.data_preprocessor(input_for(fn),False);f=m.extract_feat(batch['inputs']);obs=batch['data_samples'][0];meta=obs.metainfo;pp=m.rpn_head.predict(f,[obs],rescale=False);rp=bbox2roi([pp[0].bboxes]); assert pp[0].bboxes.shape[0]==1000
   native_bf=roi._bbox_forward;stages={}
   def capture(stage,x,rois,**kwargs):
    out=native_bf(stage,x,rois,**kwargs);stages[stage]=(rois.clone(),out['cls_score'].clone(),out['bbox_pred'].clone());return out
   roi._bbox_forward=capture
   try:tr=roi.predict_bbox(f,[meta],pp,None,rescale=True)[0]
   finally:roi._bbox_forward=native_bf
   init,cs,bp=stages[0];assert torch.equal(init,rp)
   orig0=roi.bbox_head[0].predict_by_feat(rois=(init,),cls_scores=(cs,),bbox_preds=(bp,),batch_img_metas=[meta],rcnn_test_cfg=None,rescale=True)[0]
   def stale(stage,x,rois,**kwargs):
    if stage==0:return dict(cls_score=cs,bbox_pred=bp)
    return native_bf(stage,x,rp,**kwargs)
   roi._bbox_forward=stale
   try:sr=roi.predict_bbox(f,[meta],pp,None,rescale=True)[0]
   finally:roi._bbox_forward=native_bf
   # Default method re-evaluated on the parity row through unchanged official path.
   if ii==0:
    v=roi.predict_bbox(f,[meta],pp,None,rescale=True)[0];assert torch.equal(v.bboxes,tr.bboxes) and torch.equal(v.scores,tr.scores)
   rows={v:pack(q,obs,roi) for v,q in [('F',orig0),('T',tr),('S',sr)]}
   movements=[float((stages[i][0][:,1:]-rp[:,1:]).abs().mean()) for i in [1,2]]
   stats=dict(seconds=time.monotonic()-t,n=[len(v) for v in rows.values()],stage12_mean_abs_shift_px=movements,T_S_decodes_changed=int((tr.bboxes!=sr.bboxes).any(1).sum()))
   if ii==0:
    olda=np.asarray(old);new=np.asarray(rows['T']);initcmp=[]
    for p in olda[:100]:
     sel=new[new[:,0]==p[0]]
     if len(sel):initcmp.append(float(np.abs(p[1:5]-sel[:,1:5]).max(1).min()))
    stats['original_GPU_comparison']=dict(old=len(old),T=len(new),median_nearest_max_abs_coord=float(np.median(initcmp)),top100_within_1e_3=sum(v<.001 for v in initcmp),max=float(max(initcmp)),score0=[float(olda[0,-1]),float(new[0,-1])])
   payload=gzip.compress(json.dumps(dict(stages=rows,receipt=stats),separators=(',',':')).encode(),mtime=0)
   tmp=se.with_suffix('.tmp');tmp.write_bytes(payload);os.link(tmp,se);tmp.unlink()
   print(ii,stem,round(stats['seconds'],1),stats.get('original_GPU_comparison'),flush=True)
 rec=dict(parent_sha=PIN,source=R.sha(Path(__file__)),epoch=26,train_images=24,blind=True,pin=R.sha(ref),elapsed=time.monotonic()-t0,cpu=time.process_time(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,shards={Path(s).stem:R.sha(leaves/(Path(s).stem+'.json.gz')) for s in calls})
 (OUT/'stage_seal.json').open('x').write(json.dumps(rec,indent=2))
if __name__=='__main__':
 # Required vendor imports happen through original runtime before MMDetection submodules.
 import torch
 torch=R.runtime()
 # runtime sets CPU interop threads and registers extractor once.
 R.runtime=lambda :torch
 run()
