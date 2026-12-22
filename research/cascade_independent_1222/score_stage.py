"""Read sealed Train1400 native stage interventions; no training, release or fusion."""
from pathlib import Path
import os,sys,json,gzip,hashlib,collections,numpy as np
R=Path.home()/'projects/mmd';N=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/cascade'
assert Path.cwd()==R and os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path[:0]=[str(R/'runs/research/dot62-blank-search-20261221'),str(R)]
from census import iou,xy
import e05_competition_eval as E
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
seal=json.loads((N/'stage_seal.json').read_bytes())
db=json.loads((R/'runs/data/mmd-r11-coco/train.json').read_bytes());m={i['id']:i for i in db['images']};gt=collections.defaultdict(list)
for ann in db['annotations']:
 if ann['iscrowd']:continue
 i=m[ann['image_id']];x,y,w,h=ann['bbox'];gt[Path(i['file_name']).stem].append(E.Box(ann['category_id'],((x+w/2)/i['width'],(y+h/2)/i['height'],w/i['width'],h/i['height'])))
raw={};trs={};ap={};B={};parity=None;stats=[]
for s,ss in seal['shards'].items():
 f=N/'native'/(s+'.json.gz');assert sha(f)==ss;z=json.loads(gzip.decompress(f.read_bytes()));stats.append(z['receipt'])
 if s not in gt:
  assert parity is None and 'original_GPU_comparison' in z['receipt'];parity=z['receipt']['original_GPU_comparison'];continue
 trs[s]=gt[s]
 for k,rows in z['stages'].items():
  B.setdefault(k,{})[s]=[E.Box(int(p[0]),tuple(p[1:5]),p[-1]) for p in rows]
assert len(trs)==24 and set(B)=={'F','S','T'} and parity
th=np.array(E.IOU_THRESHOLDS);arr={};cov={}
for k,bank in B.items():
 ap[k]=E.score_competition(trs,bank);hits=[];v0=[]
 for s,rr in trs.items():
  cls=np.array([v.category for v in rr]);xx=np.array([v.xyxy for v in rr]);bb=E.top_predictions(bank[s]);bx=np.array([p.xyxy for p in bb]);sc=np.array([p.category for p in bb]);v=iou(bx,xx)*(cls[None,:]==sc[:,None]);h=np.zeros((len(rr),10),bool)
  for j,t in enumerate(th):
   for aa in v:
    ok=(aa>=t)&~h[:,j]
    if ok.any():h[np.where(ok,aa,-1).argmax(),j]=True
  hits.append(h);v0.append(v.max(0)[:,None]>=th)
 arr[k]=np.concatenate(hits);cov[k]=np.concatenate(v0)
deltas={}
for k in ['S','F']:
 deltas[k]=dict(T_minus_pp=100*(ap['T']['mAP50-95']-ap[k]['mAP50-95']),TP_gained=(arr['T']&~arr[k]).sum(0).tolist(),TP_lost=(arr[k]&~arr['T']).sum(0).tolist(),native_class_gained=(cov['T']&~cov[k]).sum(0).tolist(),native_class_lost=(cov[k]&~cov['T']).sum(0).tolist())
out=dict(Train1400_in_sample=True,images=len(trs),targets=sum(map(len,trs.values())),prediction_seal=sha(N/'stage_seal.json'),real_kernel_code=seal['source'],old_GPU_parity=parity,per_image_time_median=float(np.median([z['seconds'] for z in stats])),classwise_and_overall=ap,thresholds=th.tolist(),T_comparison=deltas)
with (N/'stage_result.json').open('x') as f:json.dump(out,f,indent=1,sort_keys=True)
