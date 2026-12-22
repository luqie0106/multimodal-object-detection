"""New information vs native capacity, not oracle AP. Post-seal reads only."""
from pathlib import Path
import sys,gzip,json,hashlib
import numpy as np
from collections import Counter,defaultdict
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222';assert Path.cwd()==R
sys.path[:0]=[str(R),str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census,e05_competition_eval as E
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
seal=json.loads((D/'before-labels.json').read_bytes());audit=json.loads((D/'audit.json').read_bytes());assert audit['blind_seal']==h(D/'before-labels.json')
im={r['id']:r for r in census.load('B')['images']};g=defaultdict(list)
for a in census.load('B')['annotations']:
 if a['iscrowd']:continue
 i=a['image_id'];w,hh=im[i]['width'],im[i]['height'];x,y,ww,h2=a['bbox'];g[i].append(E.Box(a['category_id'],((x+ww/2)/w,(y+h2/2)/hh,ww/w,h2/hh)))
old={k:census.load(k) for k in 'FRD'};old['F']=old['F']['rows'];groups=census.load('S')['scene_groups']
cases=[];TP={k:[] for k in ('V','C','VR')};raw={k:[] for k in TP};strict={k:[] for k in TP};tt=np.array(E.IOU_THRESHOLDS)
for key,v in seal['b_shards'].items():
 i=int(key);gt=g[i];s=Path(im[i]['file_name']).stem;f=D/'B'/(key+'.json.gz');assert h(f)==v;arms=json.loads(gzip.decompress(f.read_bytes()))
 cl=np.array([b.category for b in gt],int);xy=np.array([b.xyxy for b in gt]).reshape(-1,4);oa=np.zeros(len(gt))
 for z in old.values():
  y=np.array(z[s],float).reshape(-1,6);zz=census.iou(xy,census.xy(y[:,1:5]));oa=np.maximum(oa,zz.max(1,initial=0))
 cases.extend(zip([str(groups[s])]*len(gt),cl,oa))
 for k in TP:
  bank=[E.Box(int(r[0]),tuple(r[1:5]),float(r[5])) for r in arms[k]];p=E.top_predictions(bank);wins=np.zeros((len(gt),10),bool)
  for r in p:
   m=sorted([(j,E.iou(r.xyxy,b.xyxy)) for j,b in enumerate(gt) if r.category==b.category],key=lambda x:-x[1])
   for a,t in enumerate(tt):
    for j,over in m:
     if over<t:break
     if not wins[j,a]:wins[j,a]=True;break
  TP[k].append(wins)
  def covered(bs):
   return np.array([max((E.iou(b.xyxy,v.xyxy) for v in bs if v.category==b.category),default=0) for b in gt])[:,None]>=tt[None,:]
  raw[k].append(covered(bank));strict[k].append(covered(p))
for q in (TP,raw,strict):
 for k in q:q[k]=np.concatenate(q[k],0)
sc=np.array([v[0] for v in cases]);cl=np.array([v[1] for v in cases]);oa=np.array([v[2] for v in cases]);assert len(cl)==audit['GT']
def count(m):return {'GT':int(m.sum()),'scenes':len(set(sc[m].tolist())),'classes':dict(Counter(E.CLASSES[k] for k in cl[m]))}
out={}
for a,t in enumerate(tt):
 out[f'{t:.2f}']={}
 for name,m in [('old_any_below_this_IoU',oa<t),('old_any_below_050',oa<.50),('all',oa>=0)]:
  z=out[f'{t:.2f}'][name]={'eligible':count(m)}
  for k,b in [('V','C'),('VR','C'),('C','V')]:
   q=m&raw[k][:,a]&~raw[b][:,a];z[f'{k}_only_raw_vs_{b}']={'raw300':count(q),'native_top100':count(q&strict[k][:,a]),'native_actual_TP':count(q&TP[k][:,a])}
   assert not np.any(TP[k][:,a]&~strict[k][:,a])
 target=audit['cohorts'][str(t)]['all']['native'];assert all(int(TP[k][:,a].sum())==target[k]['GT'] for k in TP)
(D/'opportunities.json').write_text(json.dumps(dict(meaning='Same GT identities: source mapped raw300 same-class qualifies, other mapped raw300 does not; one-to-one native top100 is still NOT a mature-pool TP. Old absence evaluated at requested threshold or fixed .50 separately.',by_iou=out),indent=2))
