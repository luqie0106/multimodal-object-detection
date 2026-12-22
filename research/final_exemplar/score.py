from ioex import *
from collections import defaultdict,Counter
import time,ctypes,select
sys.path.insert(0,str(R));import e05_competition_eval as E
assert Path.cwd()==R
def main():
 if not (D/'sealed-before-labels.json').exists() and len(sys.argv)>1:
  fd=ctypes.CDLL(None).pidfd_open(int(sys.argv[1]),0)
  if fd>=0:p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
 se=json.loads((D/'sealed-before-labels.json').read_text());assert se['n']==700
 raw={}
 for fn,v in se['shards'].items():
  f=D/'native'/fn;assert dig(f)==v;z=json.loads(f.read_text());raw[z['name']]=z['arms']
 C=cc();B=C.load('B');groups=C.load('S')['scene_groups']; banks={k:C.load(k) for k in 'FRD'};banks['F']=banks['F']['rows']
 gt=defaultdict(list);annotations=defaultdict(list)
 for r in B['annotations']:
  if not r['iscrowd']:annotations[r['image_id']].append(r)
 info={};out={}
 for im in B['images']:
  name=im['file_name']; assert name in raw;k=Path(name).stem;v=annotations[im['id']]
  for r in v:
   x,y,w,hh=r['bbox'];W,H=im['width'],im['height'];gt[name].append(E.Box(int(r['category_id']),((x+w/2)/W,(y+hh/2)/H,w/W,hh/H)))
  boxes=np.array([o.xyxy for o in gt[name]],float).reshape(-1,4);cl=np.array([o.category for o in gt[name]],int)
  nat=np.vstack([np.array(b[k]) for b in banks.values()]);nat=nat[(nat[:,3]>0)&(nat[:,4]>0)]
  m=C.iou(boxes,C.xy(nat[:,1:5]));anyold=m.max(1) if len(nat) else np.zeros(len(v));old=(m*(cl[:,None]==nat[None,:,0])).max(1) if len(nat) else np.zeros(len(v))
  info[name]=(boxes,cl,anyold,old,str(groups[k]),[r['id'] for r in v])
 assert sum(np.sum(t[2]<.5) for t in info.values())==169
 for arm,other in [('F',None),('T',None),('S',None),('F','T'),('T','F'),('T','S'),('S','T')]:
  key=arm if other is None else arm+'_matched_'+other;pred={};cache=[]
  for name,bank in raw.items():
   v=bank[arm] if other is None else bank[arm][:min(len(bank[arm]),len(bank[other]))]
   pred[name]=[E.Box(int(c),((x+X)/2,(y+Y)/2,X-x,Y-y),conf) for c,conf,x,y,X,Y in v];ref,cl,ag,og,sc,idx=info[name];qa=np.array([o.xyxy for o in pred[name]],float).reshape(-1,4);cq=np.array([o.category for o in pred[name]])
   m=C.iou(ref,qa);anynew=m.max(1) if len(v) else np.zeros(len(ref));cnew=(m*(cl[:,None]==cq[None,:])).max(1) if len(v) else np.zeros(len(ref))
   used={}
   for t in E.IOU_THRESHOLDS:
    avail=set();ranked=E.top_predictions(pred[name]);assert len(ranked)==len(v)
    for row in ranked:
     if not len(ref):continue
     cands=[(E.iou(row.xyxy,np.asarray(b)),j) for j,b in enumerate(ref) if cl[j]==row.category and j not in avail]
     if cands:
      ov,j=max(cands,key=lambda x:(x[0],-x[1]))
      if ov>=t:avail.add(j)
    used[t]=avail
   for j,qid in enumerate(idx):cache.append(dict(gt=qid,sc=sc,c=int(cl[j]),anyold=float(ag[j]),cold=float(og[j]),anynew=float(anynew[j]),cnew=float(cnew[j]),matched=[bool(j in used[t]) for t in E.IOU_THRESHOLDS]))
  q=E.score_competition(gt,pred);total=sum(map(len,pred.values()));dist={}
  for j,t in enumerate(E.IOU_THRESHOLDS):
   hit=[row for row in cache if row['matched'][j]];ex=[r for r in hit if r['anyold']<t]
   dist['%.2f'%t]=dict(matched=len(hit),false_or_duplicate=total-len(hit),hit_scenes=len(set(r['sc'] for r in hit)),true_with_old_any_geometry_absent=len(ex),true_with_old_class_only_absent=sum(r['anyold']>=t and r['cold']<t for r in hit),any_new_old_absent=sum(r['anynew']>=t and r['anyold']<t for r in cache),exclusive_scenes=len(set(r['sc'] for r in ex)),exclusive_classes=dict(Counter(str(r['c']) for r in ex)),gap169_new=sum(r['anyold']<.5 for r in hit),by_class=dict(Counter(str(r['c']) for r in hit)))
  out[key]={'predictions':total,'images_with_rows':sum(bool(v) for v in pred.values()),'official':q,'actual':dist}
  put(D/('OOF-GT-'+key+'.json'),cache)
 put(D/'score.json',dict(arms=out,seal_sha=dig(D/'sealed-before-labels.json'),train_split='A700 scene-hashed frames -> B700 full',actual_thresholds=E.IOU_THRESHOLDS,official_script=dig(Path(E.__file__)),per_target_sha={f.name:dig(f) for f in sorted(D.glob('OOF-GT-*.json'))}))
 for k,v in out.items():print(k,v['predictions'],round(100*v['official']['mAP50-95'],6),{t:[q['matched'],q['true_with_old_any_geometry_absent']] for t,q in v['actual'].items()})
if __name__=='__main__':main()
