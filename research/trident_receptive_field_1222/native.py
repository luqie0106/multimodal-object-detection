"""One shared Trident trunk, independently capped native RPNs, blind B32 before target recall."""
from pathlib import Path as P
import os,sys,hashlib,json,collections,copy,gzip
import cv2,numpy as np,torch
R=P.home()/'projects/mmd';D=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/trident'; U=R/'external/mmdetection-r18';dep=R/'runs/research/astra-codino-prep-20261217a/v1/py'
sys.path[:0]=[str(R),str(U),str(dep)]
from r18_ops import install
install()
from mmengine.config import Config
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from mmdet.structures import DetDataSample
dp=R/'runs/research/dot62-detic-native-20261222a';sys.path.append(str(dp))
from detic_probe import frames,pin
from detic_b700_audit import raw,loc,mat
def boot():
 register_all_modules(init_default_scope=True);torch.set_num_threads(1);cv2.setNumThreads(0)
 cfg=Config.fromfile(str(U/'configs/tridentnet/tridentnet_r50-caffe_ms-3x_coco.py'))
 cfg.model.backbone.init_cfg=None;cfg.model.roi_head.shared_head.init_cfg=None;cfg.model.backbone.test_branch_idx=-1;cfg.model.roi_head.test_branch_idx=-1
 m=MODELS.build(cfg.model);w=D/'donor.pth';sha=pin(w);assert sha.startswith('46d227ba');z=torch.load(w,map_location='cpu',weights_only=False)['state_dict'];mis,extra=m.load_state_dict(z,strict=False);assert not extra and not [x for x in mis if not x.endswith('num_batches_tracked')],(mis,extra)
 return m.eval().requires_grad_(False),sha
def dump(p,v):
 t=p.with_suffix('.tmp');assert not p.exists();t.write_bytes(gzip.compress(json.dumps(v,allow_nan=False).encode(),1,mtime=0));os.replace(t,p)
def extract():
 m,donor=boot();rows=frames(32)
 for rec in rows:
  nm=rec['file_name'];stem=P(nm).stem;out=D/'raw'/(stem+'.json.gz')
  if out.exists():
   v=json.loads(gzip.decompress(out.read_bytes()));assert v['donor']==donor and v['code']==pin(P(__file__));continue
  p=R/'datasets/Train2000/visible'/nm;im=cv2.imread(str(p));h,w=im.shape[:2];assert (w,h)==(rec['width'],rec['height']);fac=1024/max(w,h);W,H=round(w*fac),round(h*fac)
  x=torch.from_numpy(cv2.resize(im,(W,H))).permute(2,0,1).contiguous();s=DetDataSample(metainfo=dict(ori_shape=(h,w),img_shape=(H,W),scale_factor=(W/w,H/h),flip=False,flip_direction=None))
  with torch.inference_mode():
   u=m.data_preprocessor(dict(inputs=[x],data_samples=[s]),False);feat=m.extract_feat(u['inputs']);assert len(feat)==1 and feat[0].shape[0]==3
   # The same input pixel tensor, the same shared RPN. No borrowed boxes or GT.
   arm=m.rpn_head.predict(feat,[u['data_samples'][0]]*3,rescale=False);assert len(arm)==3
   banks=[]
   for aset in arm:
    sel=aset.bboxes[:300].div(torch.tensor([W,H,W,H]));sc=aset.scores[:300];banks.append(torch.cat([sel,sc[:,None]],1).tolist())
   shape=feat[0].shape
   rms=[float((feat[0][i]-feat[0][1]).square().mean().sqrt()) for i in range(3)]
  dump(out,dict(input_sha=pin(p),donor=donor,code=pin(P(__file__)),stem=stem,feat_shape=list(shape),rms_delta=rms,banks=banks))
 p=D/'seal.json';v={P(r['file_name']).stem:pin(D/'raw'/(P(r['file_name']).stem+'.json.gz')) for r in rows}
 if not p.exists():p.write_text(json.dumps(v,sort_keys=True))
 assert json.loads(p.read_text())==v
def audit():
 seal=json.loads((D/'seal.json').read_text());bd=raw('B'); old={k:raw(k) for k in 'FRD'};old['F']=old['F']['rows'];g=collections.defaultdict(list)
 for v in bd['annotations']:
  if not v['iscrowd']:g[v['image_id']].append(v)
 allrows=[];rms=[];scenes=set()
 for im in bd['images']:
  s=P(im['file_name']).stem
  if s not in seal:continue
  zpath=D/'raw'/(s+'.json.gz');assert pin(zpath)==seal[s];z=json.loads(gzip.decompress(zpath.read_bytes()));rms.append(z['rms_delta']);w,h=im['width'],im['height'];ys=g[im['id']];gt=np.array([y['bbox'] for y in ys],float).reshape(-1,4);coords=gt.copy();coords[:,2:]+=coords[:,:2];coords/=[w,h,w,h];abc=[]
  for b in z['banks']:
   a=np.array(b).reshape(-1,5);abc.append(mat(coords,a[:,:4]).max(1,initial=0))
  og=np.concatenate([np.asarray(o[s],float) for o in old.values()]);og=og[(og[:,3]>0)&(og[:,4]>0)];prev=mat(coords,loc(og[:,1:5])).max(1,initial=0)
  for i,y in enumerate(ys):allrows.append(dict(stem=s,cl=y['category_id'],side=(gt[i,2]*gt[i,3])**.5*1024/max(w,h),old=prev[i],v=[p[i] for p in abc]))
 out={'scope':'32 fixed B700 scenes, no detector classification or final TP; same native RPN top300 per dilation','n':len(allrows),'rms_delta_mean':np.mean(rms,axis=0).tolist(),'sealed_native_sha256':pin(D/'seal.json'),'rates':{}}
 for t in (.5,.75,.85,.9,.95):
  k={};out['rates'][str(t)]=k
  for scale,pred in [('all',lambda x:True),('small',lambda x:x<32),('medium',lambda x:32<=x<96),('large',lambda x:x>=96)]:
   r=[a for a in allrows if pred(a['side'])];v=np.array([a['v'] for a in r]).reshape(-1,3);o=np.array([a['old'] for a in r]); covered=v>=t;olds=o>=t
   gains=[];loss=[]
   for j in [0,1,2]:
    idx=covered[:,j]&~covered[:,1]&~olds
    gains.append({'n':int(idx.sum()),'scenes':len({a['stem'] for i,a in enumerate(r) if idx[i]}),'classes':dict(collections.Counter(a['cl'] for i,a in enumerate(r) if idx[i]))})
    loss.append(int((covered[:,1]&~covered[:,j]&~olds).sum()))
   k[scale]=dict(n=len(r),native_each=covered.sum(0).tolist(),new_vs_center_and_old=gains,lost_vs_center_also_absent_old=loss,old_50_missing=int((o<.5).sum()),rescued_old50_after_center_miss=[int(((o<.5)&(~covered[:,1])&covered[:,j]).sum()) for j in range(3)])
 outp=D/'audit.json';outp.write_text(json.dumps(out,indent=1));print(json.dumps({k:v['all'] for k,v in out['rates'].items()}))
if __name__=='__main__':extract();audit()
