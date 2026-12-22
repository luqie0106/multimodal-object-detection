"""Evaluate eight sealed B700 scenes with official twelve-class greedy competition evaluator."""
from grid import *
from collections import Counter
import numpy as np
sys.path.insert(0,str(R));import e05_competition_eval as E
sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'));import census as C
z=json.loads((D/'class-seal.json').read_bytes());assert z['prediction_sha']==sha(D/'blind-native.json.gz')
raw=json.loads(gzip.decompress((D/'blind-native.json.gz').read_bytes()));imgs={name for _,name in sel()};assert set(raw)==imgs
bb=C.load('B');ann={}
for r in bb['annotations']:
 if not r['iscrowd']:ann.setdefault(r['image_id'],[]).append(r)
gt={};info={}
banks={k:C.load(k) for k in 'FRD'};banks['F']=banks['F']['rows']
for im in bb['images']:
 name=im['file_name']
 if name not in imgs:continue
 g=ann.get(im['id'],[]);W,H=im['width'],im['height'];gt[name]=[]
 for r in g:
  x,y,w,h=r['bbox'];gt[name].append(E.Box(int(r['category_id']),((x+w/2)/W,(y+h/2)/H,w/W,h/H)))
 ref=np.array([q.xyxy for q in gt[name]],float).reshape(-1,4);cl=np.array([q.category for q in gt[name]],int);s=Path(name).stem
 old=np.vstack([a[s] for a in banks.values()]);old=old[(old[:,3]>0)&(old[:,4]>0)]
 ov=C.iou(ref,C.xy(old[:,1:5]));info[name]=(ref,cl,ov.max(1))
q={'images':len(gt),'n_GT':sum(map(len,gt.values())),'old_geometry_absent50':sum(int((v[2]<.5).sum()) for v in info.values()),'arms':{}}
load_checked=json.loads((D/'score.json').read_bytes());witness=[]
for k in 'TFS':
 pred={};rec=[];ot=[]
 for name in imgs:
  rows=raw[name][k];pred[name]=[E.Box(c,((x+X)/2,(y+Y)/2,X-x,Y-y),p) for c,p,x,y,X,Y in rows];old=info[name][2];ov=C.iou(info[name][0],np.array([r[2:] for r in rows],float).reshape(-1,4));cl=info[name][1]
  for t in E.IOU_THRESHOLDS:
   use=set()
   for j,r in enumerate(rows):
    good=[i for i,c in enumerate(cl) if i not in use and c==r[0]]
    if good:
     ix=max(good,key=lambda i:ov[i,j])
     if ov[ix,j]>=t:use.add(ix)
   if k=='T':
    for j in sorted(use):
     if old[j]<t:witness.append({'t':float(t),'scene':next(sc for sc,nm in sel() if nm==name),'gt_index':int(j),'class':int(cl[j]),'old_iou':float(old[j])})
   rec.append((t,name,len(use),sum(old[i]<t for i in use),sum(old[i]<.5 for i in use)))
   oracle=ov.max(1) if len(rows) else np.zeros(len(cl));ot.append((t,name,int((oracle>=t).sum()),int(((oracle>=t)&(old<t)).sum())))
 a=E.score_competition(gt,pred);nt=sum(map(len,pred.values()));q['arms'][k]={'preds':nt,'sample_mAP_pct':100*a['mAP50-95'],'per_iou':{}}
 for t in E.IOU_THRESHOLDS:
  n=[x for x in rec if x[0]==t];o=[x for x in ot if x[0]==t];tp=sum(x[2] for x in n)
  q['arms'][k]['per_iou'][str(t)]={'TP':tp,'FPdup':nt-tp,'TP_old_geom_absent':sum(x[3] for x in n),'common50_rescued':sum(x[4] for x in n),'scenes_with_TP':sum(x[2]>0 for x in n),'agnostic_geom_oracle':sum(x[2] for x in o),'agnostic_geom_old_absent':sum(x[3] for x in o)}
save(D/'strict-native-witness.json',witness);q['seals']={'mask':sha(D/'blind-mask-seal.json'),'class':sha(D/'class-seal.json')};assert q==load_checked
print('strict native witness',witness,flush=True)
