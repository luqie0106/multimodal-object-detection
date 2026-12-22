"""Read canonical PACO-LVIS R50 box branch only, exact native architecture and 300 predictions.
Attribute/mask predictions are downstream of and do not change native boxes."""
import os,sys,json,hashlib,resource,time,gzip
from pathlib import Path
ROOT=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-paco-final-1222';F=D/'models/r50_fpn_lvis.pth'
sys.path.insert(0,str(ROOT/'runs/research/dot62-detic-native-20261222a'));import detic_probe as ref
MAP={'trash_can':9,'ball':7,'bicycle':5,'car_(automobile)':6,'chair':3,'dog':2,'lamp':8}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4<<20):h.update(b)
 return h.hexdigest()
def save(p,d):
 b=json.dumps(d,allow_nan=False,sort_keys=True,separators=(',',':')).encode();b=gzip.compress(b,mtime=0) if p.suffix=='.gz' else b
 if p.exists():assert p.read_bytes()==b;return
 t=p.with_suffix('.part')
 with t.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 t.rename(p)
def load(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def build():
 ref.lib_path()
 import torch,cv2
 from detectron2.config import LazyConfig,instantiate
 torch.set_num_threads(1);cv2.setNumThreads(1)
 cfg=LazyConfig.load(str(ref.D/'vendor/d2/configs/new_baselines/mask_rcnn_R_50_FPN_100ep_LSJ.py')).model
 box=cfg.roi_heads.box_predictor;cfg.roi_heads.num_classes=531;box.test_score_thresh=.001;box.test_topk_per_image=300;box.use_sigmoid_ce=True
 box.use_fed_loss=True;box.get_fed_loss_cls_weights=lambda:torch.ones(531)
 # The training-only frequency buffer is replaced by the original state at load.
 model=instantiate(cfg).to('cpu').eval();assert sha(F)=='f45a7a65ee2e4bab46a4a8e3ce55bb80d4b92a29eb2faf4ef7ea4a649513b5a5'
 ck=torch.load(F,map_location='cpu',weights_only=True);src=ck.get('model',ck);target=model.state_dict()
 required={k for k in target if not k.startswith('roi_heads.mask_head.')}
 missing=sorted(required-set(src));extra=sorted(k for k in src if k not in target)
 print('weights',len(src),len(target),'missing',missing[:12],'extra',extra[:12],flush=True)
 assert not missing and all(k.startswith(('roi_heads.attr','roi_heads.attribute')) for k in extra), (missing,extra[:2])
 assert all(src[k].shape==target[k].shape for k in required)
 # Include mask tensors too when present, though branch is unused. No silent random native tensors.
 ckresult=model.load_state_dict({k:v for k,v in src.items() if k in target},strict=True);assert not ckresult.missing_keys and not ckresult.unexpected_keys
 return model,{'all_base_tensors':len(target),'required_native_tensors':len(required),'donor_only_downstream_attr_tensors':len(extra),'donor_sha':sha(F),'classes':531}
def run():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python'
 cat=load(D/'category-map.json');assert len(cat)==531
 m,meta=build();import torch,cv2
 from detectron2.data.transforms import ResizeShortestEdge
 cfg=ResizeShortestEdge([1024,1024],1024);t0=time.monotonic()
 tag=sys.argv[1];n=int(sys.argv[2]);lst=load(D.parent/'dot-pose-final-1222'/('roster-'+tag+'.json'))[:n];dest=D/tag;dest.mkdir(exist_ok=True);sealed={}
 with torch.inference_mode():
  for r in lst:
   name=r['file'];p=dest/(Path(name).stem+'.json.gz')
   if not p.exists():
    image=cv2.imread(str(ROOT/'datasets/Train2000/visible'/name));h,w=image.shape[:2];x=cfg.get_transform(image).apply_image(image)
    data=[dict(image=torch.as_tensor(x.astype('float32').transpose(2,0,1).copy()),height=h,width=w)];im=m.preprocess_image(data);ff=m.backbone(im.tensor);pp,_=m.proposal_generator(im,ff,None)
    zz=m.roi_heads._forward_box(ff,pp)[0];H,W=zz.image_size;raw=[]
    for cls,bb,s in zip(zz.pred_classes.tolist(),zz.pred_boxes.tensor.tolist(),zz.scores.tolist()):
     nam=cat[cls];parent=nam.split(':')[0]
     if parent in MAP:raw.append([nam,float(s),bb[0]/W,bb[1]/H,bb[2]/W,bb[3]/H])
    assert len(zz)<=300;save(p,{'name':name,'wh':[w,h],'all_rows':len(zz),'all_proposals':len(pp[0]),'kept_whole_or_part':raw})
    if len(sealed)<4:print(name,len(zz),len(raw),sum(':' in x[0] for x in raw),flush=True)
   sealed[name]=sha(p)
 save(D/f'{tag}-{n}-seal.json',{'meta':meta,'rows':sealed,'old_boxes_used':False,'GT_used':False})
 print(tag,n,'wall',time.monotonic()-t0,'peakMiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
if __name__=='__main__':run()
