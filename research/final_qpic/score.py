"""Actual class-correct greedy TP and historical geometry/semantic absences after blind seal."""
from entry import *
from collections import defaultdict
import numpy as np
ROOT=R
def cc():
 sys.path.insert(0,str(R/"runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source"));import census;return census
from collections import Counter
sys.path.insert(0,str(ROOT));import e05_competition_eval as E
def main():
 os.chdir(R)  # canonical census uses repository-relative, fingerprint-pinned assets
 z=load(D/'class-seal.json');assert z['prediction_sha']==sha(D/'blind-native.json.gz');raw=load(D/'blind-native.json.gz')
 C=cc();allb=C.load('B');gt=defaultdict(list);ann=defaultdict(list);ctx={}
 for a in allb['annotations']:
  if not a['iscrowd']:ann[a['image_id']].append(a)
 old={k:C.load(k) for k in 'FRD'};old['F']=old['F']['rows']
 for im in allb['images']:
  name=im['file_name']
  if name not in raw:continue
  w,h=im['width'],im['height'];gt[name]=[]
  for a in ann[im['id']]:
   x,y,ww,hh=a['bbox'];gt[name].append(E.Box(int(a['category_id']),((x+ww/2)/w,(y+hh/2)/h,ww/w,hh/h)))
  pred=np.vstack([a[Path(name).stem] for a in old.values()]);pred=pred[(pred[:,3]>0)&(pred[:,4]>0)];ov=C.iou(np.array([t.xyxy for t in gt[name]]).reshape(-1,4),C.xy(pred[:,1:5]));cls=np.array([b.category for b in gt[name]],int)
  ctx[name]=(cls,ov.max(1),(ov*(cls[:,None]==pred[:,0])).max(1))
 ns=sum(map(len,gt.values()));eligible=sum(int(np.isin(v[0],list(set(MAP.values()))).sum()) for v in ctx.values());gap=sum(int((np.isin(v[0],list(set(MAP.values())))&(v[1]<.5)).sum()) for v in ctx.values())
 dt={};detail={}
 def assess(a):
  banks={name:[E.Box(c,((x+X)/2,(y+Y)/2,X-x,Y-y),v) for c,v,x,y,X,Y in rows[a]] for name,rows in raw.items()};f=E.score_competition(gt,banks);rec=[];count=sum(map(len,banks.values()))
  for name,p in banks.items():
   target=gt[name];cl,og,cs=ctx[name];x=C.iou(np.array([b.xyxy for b in target]).reshape(-1,4),np.array([b.xyxy for b in p]).reshape(-1,4))
   for t in E.IOU_THRESHOLDS:
    used=set()
    for j,b in enumerate(p):
     jj=[i for i,c in enumerate(cl) if c==b.category and i not in used]
     if jj:
      ix=max(jj,key=lambda i:x[i,j])
      if x[ix,j]>=t:used.add(ix)
    for i in used:rec.append((t,name,i,int(cl[i]),bool(og[i]<t),bool(og[i]>=t and cs[i]<t)))
  th={}
  for t in E.IOU_THRESHOLDS:
   g=[r for r in rec if r[0]==t];e=[r for r in g if r[4]];th[str(t)]={'TP':len(g),'unmatched':count-len(g),'TP_scenes':len(set(r[1] for r in g)),'old_any_absent':len(e),'old_any_absent_scenes':len(set(r[1] for r in e)),'old_cls_absent_geom_present':sum(r[5] for r in g),'excluded_geometry_by_class':dict(Counter(E.CLASSES[r[3]] for r in e))}
  return {'rows':count,'mAP_pct':float(100*f['mAP50-95']),'per_class_pct':{k:float(100*v['AP50-95']) for k,v in f['per_class'].items()},'thresholds':th},rec
 for a in ('F','O','T'):dt[a],detail[a]=assess(a)
 sets={a:{(str(t),n,i) for t,n,i,*_ in u} for a,u in detail.items()};extra={}
 for k,j in [('T','O'),('T','F')]:
  extra[k+'-'+j]={}
  for t in E.IOU_THRESHOLDS:
   new=[r for r in detail[k] if r[0]==t and (str(r[0]),r[1],r[2]) not in sets[j]];lost=[r for r in detail[j] if r[0]==t and (str(r[0]),r[1],r[2]) not in sets[k]]
   extra[k+'-'+j][str(t)]={'gained':len(new),'lost':len(lost),'new_historical_strict':sum(r[4] for r in new),'new_strict_scenes':len({r[1] for r in new if r[4]})}
 save(D/'paired-ids.private.json.gz',detail)
 s={'scope':'B96/96 unique training-side scenes','n_GT':ns,'covered_classes_GT':eligible,'covered_classes_old50_geometric_misses':gap,'results':dt,'contrasts':extra,'sha_of_blind':z['prediction_sha'],'private_evidence_sha':sha(D/'paired-ids.private.json.gz')};save(D/'score.json',s);print('B96 officially scored',sha(D/'score.json'),flush=True)
if __name__=='__main__':main()
