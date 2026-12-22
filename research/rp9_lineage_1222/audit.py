"""Pure index audit of existing B700 actual winner ledgers; no fusion/re-export of RP9. O365 only loaded from blind bank."""
import os,sys,json,gzip,hashlib,time
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path.home();R=H/'projects/mmd';BASE=H/'.local/share/mmd-q-ssd-20261221';P=BASE/'dot-rp9-lineage-1222';S0=R/'runs/research/rp9-b700-20261217a-recovery';OBJ=BASE/'dot-objects365-native-1222'
sys.path[:0]=[str(R),str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census,e05_competition_eval as E
assert R==Path.cwd() and os.environ.get('CUDA_VISIBLE_DEVICES')==''
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def pin(p,h):assert sha(p)==h,p;return p
def arr(s,w,h):
 a,b,c,d=s;return ((a+c)/2/w,(b+d)/2/h,(c-a)/w,(d-b)/h)
def match_order(g,bank):
 pred=E.top_predictions(bank);res=np.zeros((len(g),len(E.IOU_THRESHOLDS)),bool)
 for v in pred:
  pairs=sorted(((i,E.iou(v.xyxy,k.xyxy)) for i,k in enumerate(g) if v.category==k.category),key=lambda v:-v[1])
  for z,t in enumerate(E.IOU_THRESHOLDS):
   for i,u in pairs:
    if u<t:break
    if not res[i,z]:res[i,z]=True;break
 return res
def main():
 cm=read(S0/'complete.json');assert cm['outcome']=='COMPLETE' and cm['h600'] is False
 sr=read(pin(S0/'scores.json',cm['assets']['scores.json']));nr=read(pin(S0/'native.json',cm['assets']['native.json']));assert nr['steps']==2100 and nr['head_only'];lg=read(pin(S0/'gt-matches.json.gz',sr['matches_sha']));joint=read(pin(S0/'joint.json.gz',sr['joint_sha']));pin(S0/'adapt_cls.pth',nr['head_sha256']);pin(S0/'native.jsonl.gz',nr['candidate_sha256'])
 B=census.load('B');scene=census.load('S')['scene_groups']; ims={r['id']:r for r in B['images']}; dims={Path(r['file_name']).stem:(r['width'],r['height']) for r in ims.values()}; gt=defaultdict(list); ids=defaultdict(list)
 for a in B['annotations']:
  if a.get('iscrowd'):continue
  im=ims[a['image_id']];s=Path(im['file_name']).stem;w,h=dims[s];x,y,ww,hh=a['bbox'];gt[s].append(E.Box(int(a['category_id']),((x+ww/2)/w,(y+hh/2)/h,ww/w,hh/h)));ids[s].append(a['id'])
 assert len(ims)==700 and sum(map(len,gt.values()))==5296; stems=sorted(dims)
 F=census.load('F')['rows'];R0=census.load('R');DD=census.load('D')
 OP=read(pin(OBJ/'before-labels.json','723597ec21e683d603ac9e6aabb727ed596dc023c45379c8e1aa5072ae6d0f7f'));nats={k:{} for k in ('RP','O','C','joint')}
 for f,h in OP['shards'].items():
  d=read(pin(OBJ/'shards'/f,h))
  for k,rows in d.items():
   for name,bb in rows.items():nats[k][Path(name).stem]=[E.Box(v[0],tuple(v[1:5]),v[5]) for v in bb]
 for s,rows in joint.items():nats['joint'][s]=[E.Box(v[0],tuple(v[1:5]),v[5]) for v in rows]
 with gzip.open(S0/'native.jsonl.gz','rt') as fo:
  for line in fo:
   z=json.loads(line);assert isinstance(z,list) and len(z)==3
   s,proposals,keep=z;w,h=dims[s];m={v['query']:v for v in proposals};b=[m[q] for q in keep]
   nats['RP'][s]=[E.Box(v['cls'],arr(v['xyxy'],w,h),v['score']) for v in b]
 assert all(set(v)==set(stems) for v in nats.values());ap=E.score_competition(dict(gt),nats['RP']);assert abs(ap['mAP50-95']-sr['scores']['native']['mAP50-95'])<1e-12
 mat={k:[] for k in nats}; geo=[];same=[];sc=[];cls=[];w0=[[] for t in range(4)]; targetid=[]
 for s in stems:
  target=gt[s];g=np.asarray([v.xyxy for v in target]).reshape(-1,4);c=np.array([v.category for v in target],int)
  xs=np.concatenate([np.asarray(x[s]).reshape(-1,6) for x in (F,R0,DD)]);iou=census.iou(g,census.xy(xs[:,1:5]));geo.extend(iou.max(1,initial=0));same.extend((iou*(xs[:,0]==c[:,None])*(xs[:,5]>=.001)).max(1,initial=0))
  for k,m in nats.items():mat[k].append(match_order(target,m[s]))
  cls.extend(c);sc.extend([str(scene[s])]*len(c));targetid.extend(ids[s])
  for i,th in enumerate((.5,.75,.9,.95)):
   si=next(j for j,t in enumerate(E.IOU_THRESHOLDS) if abs(th-t)<1e-9);v=lg[str(th)][s];mask=np.asarray([j in v['W0_covered'] for j in range(len(c))],bool);w0[i].extend(mask)
   assert set(np.flatnonzero(mat['RP'][-1][:,si]))==set(v['native_matched']) and set(np.flatnonzero(mat['joint'][-1][:,si]))==set(v['joint_matched'])
 mat={k:np.concatenate(v) for k,v in mat.items()};geo=np.asarray(geo);same=np.asarray(same);cls=np.asarray(cls);sc=np.asarray(sc);assert len(set(targetid))==len(cls)==5296
 def cnt(q):return {'GT':int(q.sum()),'scenes':len(set(sc[q])),'class':np.bincount(cls[q],minlength=12).tolist()}
 out={}
 for ti,t in enumerate(E.IOU_THRESHOLDS):
  q={};out[str(t)]=q;rp=mat['RP'][:,ti];other=mat['O'][:,ti]|mat['C'][:,ti]
  for key,mask in [('strict_absent',geo<t),('geometry_present_class_absent',(geo>=t)&(same<t)),('already_same',same>=t),('all',np.ones_like(rp))]:
   c={};q[key]=c;c['rp']=cnt(rp&mask);c['rp_neither_O_nor_C']=cnt(rp&mask&~other);c['shared_with_O_or_C']=cnt(rp&mask&other)
   if t in (.5,.75,.9,.95):
    idx=(.5,.75,.9,.95).index(t);gain=mat['joint'][:,ti]&~np.asarray(w0[idx]);loss=~mat['joint'][:,ti]&np.asarray(w0[idx]);c['historical_final_rp_neither_O_nor_C_gain']=cnt(gain&mask&rp&~other);c['historical_final_rp_gain']=cnt(gain&mask&rp);c['historical_all_final_loss']=cnt(loss&mask)
 res={'native_AP_pct':100*ap['mAP50-95'],'oldW0_AP_pct':100*sr['scores']['W0']['mAP50-95'],'oldW0_RP_AP_pct':100*sr['scores']['W0+RP9']['mAP50-95'],'native_rows_original':nr['rows_before'],'GT':len(cls),'B700_scenes':len(set(sc)),'classes':list(E.CLASSES),'opportunities':out,'hashes':{f:sha(S0/f) for f in ('rp9.py','rp9.pth','adapt_cls.pth','native.jsonl.gz','scores.json','complete.json','gt-matches.json.gz','joint.json.gz')},'Caution':'B700, historical A-fit weak W0; few same-scene targets can coincide. No mature AP.'}
 with (P/'audit.json').open('x') as f:json.dump(res,f,allow_nan=False,indent=2)
if __name__=='__main__':main()
