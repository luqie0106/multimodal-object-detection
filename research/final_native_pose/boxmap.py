"""One shared four-parameter expansion. No per-target regression or B labels."""
from freeze import *
from collections import defaultdict
import numpy as np
def between(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);isect=np.maximum(0.,hi-lo).prod()
 return isect/max(1e-12,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-isect)
def label(b,wh):
 a=np.array(b['bbox'],float)/np.array([*wh,*wh]);a[2:]+=a[:2];return a
def apply(x,m):
 z=np.array(x,float);return np.clip(z+m*np.tile(z[2:]-z[:2],2),0,1).tolist()
def run():
 ra=load(D/'roster-A.json');s=load(D/'A-seal.json');a=cmod().load('A')
 ids={im['file_name']:im['id'] for im in a['images']};gt=defaultdict(list)
 for an in a['annotations']:
  if not an['iscrowd'] and an['category_id']==0:gt[an['image_id']].append(an)
 ratios=[];sc=set()
 for r in ra:
  name=r['file'];p=D/'A'/(Path(name).stem+'.json');assert sha(p)==s['files'][name];v=load(p);bb=[label(an,v['wh']) for an in gt[ids[name]]];used=set()
  for row in v['arms']['T']:
   box=np.array(row['box']);ctr=(box[:2]+box[2:])/2
   pairs=[(between(t,box),i,t) for i,t in enumerate(bb) if i not in used and np.all(t[:2]<=ctr) and np.all(ctr<=t[2:])]
   if not pairs:continue
   iou,i,t=max(pairs,key=lambda v:v[0])
   if iou<.25:continue
   used.add(i);ratios.append((t-box)/np.tile(box[2:]-box[:2],2));sc.add(r['scene'])
 m=np.median(ratios,axis=0) if ratios else np.zeros(4);out={'fit_matches':len(ratios),'fit_scenes':len(sc),'margin':m.tolist(),'train_roster':sha(D/'roster-A.json'),'A-seal':sha(D/'A-seal.json')};save(D/'fit.json',out)
 bs=load(D/'B-seal.json');result={}
 for r in load(D/'roster-B.json'):
  name=r['file'];p=D/'B'/(Path(name).stem+'.json');assert sha(p)==bs['files'][name];rr=load(p)
  result[name]={k:[[0,float(1-np.exp(-v['confidence']/10)),*apply(v['box'],np.zeros(4) if k=='O' else m)] for v in rr['arms']['S' if k=='S' else 'T']] for k in ('T','S','O')}
  for k,other in [('T','S'),('S','T')]:
   result[name][k+'_q']=result[name][k][:min(len(result[name][k]),len(result[name][other]))]
 save(D/'blind-b-boxes.json.gz',result);save(D/'blind-b-class-seal.json',{'fit':sha(D/'fit.json'),'boxes_sha':sha(D/'blind-b-boxes.json.gz'),'B_labels_read':False});print(out,'sealed B boxes',flush=True)
if __name__=='__main__':run()
