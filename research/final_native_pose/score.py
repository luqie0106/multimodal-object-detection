"""Post-seal-only OOF candidate and exact matched-control audit, not an H600 measurement."""
from freeze import *
from collections import defaultdict
import numpy as np
from boxmap import between
sys.path.insert(0,str(R));import e05_competition_eval as E
C=cmod();q=load(D/'blind-b-class-seal.json');assert q['boxes_sha']==sha(D/'blind-b-boxes.json.gz');pred=load(D/'blind-b-boxes.json.gz');bb=C.load('B')
gt=defaultdict(list);ann=defaultdict(list)
for a in bb['annotations']:
 if not a['iscrowd']:ann[a['image_id']].append(a)
old={k:C.load(k) for k in 'FRD'};old['F']=old['F']['rows'];oldg={}
for im in bb['images']:
 name=im['file_name']
 if name not in pred:continue
 w,h=im['width'],im['height'];gt[name]=[]
 for a in ann[im['id']]:
  x,y,ww,hh=a['bbox'];gt[name].append(E.Box(int(a['category_id']),((x+ww/2)/w,(y+hh/2)/h,ww/w,hh/h)))
 raw=np.vstack([v[Path(name).stem] for v in old.values()]);raw=raw[(raw[:,3]>0)&(raw[:,4]>0)];iou=C.iou(np.array([t.xyxy for t in gt[name]]).reshape(-1,4),C.xy(raw[:,1:5]));oldg[name]=(iou.max(1),(iou*(raw[:,0]==0)[None,:]).max(1))
thresholds=np.array(E.IOU_THRESHOLDS);stat={};countgt=0;oldmiss=0
for k in ('O','T','S','T_q','S_q'):
 ab={n:[E.Box(0,((x+X)/2,(y+Y)/2,X-x,Y-y),s) for _,s,x,y,X,Y in z[k]] for n,z in pred.items()};records=[];tp=0
 for name,v in ab.items():
  ids=[i for i,b in enumerate(gt[name]) if b.category==0];oldany,oldc=oldg[name]
  if k=='O':countgt+=len(ids);oldmiss+=sum(oldany[i]<.5 for i in ids)
  for i,t in enumerate(thresholds):
   used=set()
   for b in E.top_predictions(v):
    opts=[(E.iou(b.xyxy,gt[name][idx].xyxy),idx) for idx in ids if idx not in used]
    if opts:
     ov,j=max(opts,key=lambda z:(z[0],-z[1]))
     if ov>=t:used.add(j)
   records.append((i,name,len(used),sum(oldany[j]<t for j in used),sum(oldany[j]>=t and oldc[j]<t for j in used)))
 n=sum(map(len,ab.values()));me=E.score_competition(gt,ab);stat[k]={'rows':n,'person_AP_pct':100*me['per_class']['person']['AP50-95'],'all12_mAP_pct':100*me['mAP50-95'],'threshold':{}}
 for i,t in enumerate(thresholds):
  r=[z for z in records if z[0]==i];tp=sum(z[2] for z in r)
  stat[k]['threshold'][str(t)]={'actual_person_tp':tp,'nonmatched':n-tp,'scenes':sum(z[2]>0 for z in r),'old_any_geom_absent':sum(z[3] for z in r),'old_any_geom_absent_scenes':sum(z[3]>0 for z in r),'old_person_absent_geom_present':sum(z[4] for z in r)}
save(D/'score.json',{'GT_person':countgt,'strict_old50_person':int(oldmiss),'fit':load(D/'fit.json'),'arms':stat,'Bseal':sha(D/'blind-b-class-seal.json')});print('B96 formal train-side diagnostic complete',flush=True)
