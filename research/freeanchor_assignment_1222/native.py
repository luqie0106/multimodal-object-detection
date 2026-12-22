"""Frozen, image-only B32 donor geometry, then read-only comparison with A-fit F/R/D."""
import os,sys,json,collections,gzip
from cold import P,R,N,sha,inputs,build,torch,np
det=R/'runs/research/dot62-detic-native-20261222a';sys.path.append(str(det))
from detic_probe import frames
from detic_b700_audit import raw,mat,loc
MAP={0:0,8:1,1:5,2:6}
def extract():
 m,_=build();h=m.bbox_head
 ck=torch.load(N/'retinanet_free_anchor_r50.pth',map_location='cpu',weights_only=False)['state_dict']
 from torch import nn
 conv=nn.Conv2d(256,720,3,padding=1);conv.weight.data.copy_(ck['bbox_head.retina_cls.weight']);conv.bias.data.copy_(ck['bbox_head.retina_cls.bias'])
 h.retina_cls=conv;h.num_classes=80;h.cls_out_channels=80
 from mmdet.structures import DetDataSample
 results={}
 for rec in frames(32):
  x,_=inputs(rec,[]);oh,ow=rec['height'],rec['width']; ht,wt=x.shape[-2:]
  s=DetDataSample(metainfo=dict(img_id=rec['id'],img_shape=(ht,wt),ori_shape=(oh,ow),scale_factor=(wt/ow,ht/oh),flip=False,flip_direction=None))
  with torch.inference_mode():
   z=m.data_preprocessor(dict(inputs=[x],data_samples=[s]),False)
   pred=m.predict(z['inputs'],z['data_samples'])[0].pred_instances
  results[P(rec['file_name']).stem]=[[MAP[k],(x1+x2)/2/ow,(y1+y2)/2/oh,(x2-x1)/ow,(y2-y1)/oh,sc] for (x1,y1,x2,y2),k,sc in zip(pred.bboxes.tolist(),pred.labels.tolist(),pred.scores.tolist()) if k in MAP]
 out=N/'b32-native.private.json';assert not out.exists();out.write_text(json.dumps(results,allow_nan=False));return out
def audit(p):
 bank=json.loads(p.read_text());gt=collections.defaultdict(list);bd=raw('B')
 for a in bd['annotations']:
  if not a['iscrowd']:gt[a['image_id']].append(a)
 old={k:raw(k) for k in 'FRD'};old['F']=old['F']['rows'];tot=collections.Counter();rows=[];levels=[.5,.75,.85,.9,.95]
 for im in bd['images']:
  st=P(im['file_name']).stem
  if st not in bank:continue
  g=gt[im['id']];labels=np.asarray([z['category_id'] for z in g]);gx=np.array([z['bbox'] for z in g]).astype(float).reshape(-1,4);gx[:,2:]+=gx[:,:2];gx/=np.array([im['width'],im['height']]*2)
  og=np.concatenate([np.asarray(a[st],float) for a in old.values()]);og=og[(og[:,3]>0)&(og[:,4]>0)];m=mat(gx,loc(og[:,1:5]));oc=(m*(labels[:,None]==og[:,0])*(og[:,5]>=.001)).max(1,initial=0.);oa=m.max(1,initial=0.)
  c=np.asarray(bank[st],float).reshape(-1,6);m=mat(gx,loc(c[:,1:5]));new=(m*(labels[:,None]==c[:,0])).max(1,initial=0.)
  for i,l in enumerate(labels):
   rows.append((st,int(l),float(oa[i]),float(oc[i]),float(new[i])))
  tot['gt']+=len(g);tot['old_50_geometry_missing']+=int((oa<.5).sum());tot['native_mapped_boxes']+=len(c)
 z={'frames':len(bank),'counts':dict(tot),'blind_candidates_sha256':sha(p),'native_nonreranked_80way_official_nms':True,'transfer_four_only':MAP,'thresholds':{}}
 for t in levels:
  acc={}
  for name,mask in [('correct_native',lambda a,b,c:c>=t),('correct_old_geometry_absent',lambda a,b,c:c>=t and a<t),('correct_old_class_absent',lambda a,b,c:c>=t and b<t),('old_50_blank',lambda a,b,c:c>=t and a<.5)]:
   r=[(s,l) for s,l,a,b,c in rows if mask(a,b,c)];acc[name]=dict(gt=len(r),scenes=len({s for s,l in r}),category_ids=dict(collections.Counter(l for s,l in r)))
  z['thresholds'][str(t)]=acc
 print(json.dumps(z),flush=True); (N/'b32-audit.json').write_text(json.dumps(z,indent=1)+'\n')
if __name__=='__main__':audit(N/'b32-native.private.json' if (N/'b32-native.private.json').exists() else extract())
