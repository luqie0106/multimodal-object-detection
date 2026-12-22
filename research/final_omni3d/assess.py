"""Read only native B96 seals, score one-to-one and intersect actual targets; no model."""
from native import D,ROOT,MAP,sha,save
from collections import Counter,defaultdict
import json,gzip,os,sys,numpy as np
read=lambda f:json.loads(gzip.decompress(f.read_bytes()) if f.suffix=='.gz' else f.read_bytes())
def main():
 os.chdir(ROOT);sys.path.insert(0,str(ROOT));import e05_competition_eval as E
 sys.path.insert(0,str(ROOT/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'));import census as C
 n=96;seal=read(D/f'blind-{n}.json');B=C.load('B');r={a:C.load(a) for a in 'FRD'};r['F']=r['F']['rows'];gt={};ctx={};pred=defaultdict(dict);raw={};oldgap={}
 anns=defaultdict(list)
 for a in B['annotations']:
  if not a['iscrowd']:anns[a['image_id']].append(a)
 invalid=0
 for im in B['images']:
  name=im['file_name']
  if name not in seal['rows']:continue
  p=D/'native'/(name.rsplit('.',1)[0]+'.json.gz');assert sha(p)==seal['rows'][name];x=read(p);w,h=x['wh'];gg=anns[im['id']];ggb=[]
  for a in gg:
   xx,yy,ww,hh=a['bbox'];ggb.append(E.Box(a['category_id'],((xx+ww*.5)/w,(yy+hh*.5)/h,ww/w,hh/h)))
  gt[name]=ggb;cl=np.array([a.category for a in ggb]);xy=np.array([a.xyxy for a in ggb]).reshape(-1,4);pre=np.vstack([m[im['file_name'].rsplit('.',1)[0]] for m in r.values()]);pre=pre[(pre[:,3]>0)&(pre[:,4]>0)]
  ov=C.iou(xy,C.xy(pre[:,1:5]));ctx[name]=(cl,xy,ov.max(1),((cl[:,None]==pre[:,0])*ov).max(1))
  pr={k:[] for k in ('F','T','F_all')}
  for c,s,box,proj in x['rows']:
   if box[2]<=box[0] or box[3]<=box[1]:continue
   def b(v):return E.Box(c,((v[0]+v[2])/2,(v[1]+v[3])/2,v[2]-v[0],v[3]-v[1]),s)
   pr['F_all'].append(b(box))
   if proj is None or proj[2]<=proj[0] or proj[3]<=proj[1]:invalid+=1;continue
   pr['F'].append(b(box));pr['T'].append(b(proj))
  for k,v in pr.items():pred[k][name]=sorted(v,key=lambda b:-b.confidence)
 out={};mem={}
 for k,ps in pred.items():
  scores=E.score_competition(gt,ps);sets=[set() for t in E.IOU_THRESHOLDS]
  for name,pr in ps.items():
   cl,xy,og,oldcls=ctx[name];ov=C.iou(xy,np.array([b.xyxy for b in pr]).reshape(-1,4))
   for iz,t in enumerate(E.IOU_THRESHOLDS):
    used=set()
    for j,b in enumerate(pr):
     valid=[i for i,v in enumerate(cl) if v==b.category and i not in used]
     if valid:
      i=max(valid,key=lambda i:ov[i,j])
      if ov[i,j]>=t:used.add(i)
    sets[iz].update((name,i) for i in used)
  mem[k]=sets;num=sum(map(len,ps.values()));out[k]={'n':num,'mAP_pct':100*scores['mAP50-95'],'per_class_pct':{c:100*v['AP50-95'] for c,v in scores['per_class'].items()},'iou':[]}
  for t,u in zip(E.IOU_THRESHOLDS,sets):
   g=[(nm,i) for nm,i in u if ctx[nm][2][i]<t];c=[(nm,i) for nm,i in u if ctx[nm][2][i]>=t and ctx[nm][3][i]<t]
   out[k]['iou'].append({'tp':len(u),'unmatched':num-len(u),'strict':len(g),'strict_scenes':len({nm for nm,i in g}),'strict_classes':dict(Counter(E.CLASSES[ctx[nm][0][i]] for nm,i in g)),'class_only':len(c)})
 h=[{'tp_gain':len(t-f),'tp_loss':len(f-t)} for t,f in zip(mem['T'],mem['F'])]
 save(D/'winners.private.json.gz',{k:[sorted(q) for q in ss] for k,ss in mem.items()});save(D/'score.json',{'scope':'B96 cross-scene training side','invalid_paired_projections':invalid,'gt':sum(map(len,gt.values())),'mapped_gt':sum(int(np.isin(v[0],list(MAP.values())).sum()) for v in ctx.values()),'mapped_old_geometric_miss50':sum(int((np.isin(v[0],list(MAP.values()))&(v[2]<.5)).sum()) for v in ctx.values()),'arms':out,'T-F':h,'iou':list(E.IOU_THRESHOLDS),'blind_sha':sha(D/f'blind-{n}.json'),'winner_sha':sha(D/'winners.private.json.gz')})
if __name__=='__main__':main()
