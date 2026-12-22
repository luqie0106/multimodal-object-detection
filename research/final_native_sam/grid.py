"""Frozen no-box uniform grid. Eight hash-selected B700 scenes, no label access."""
from pathlib import Path
import sys,os,hashlib,json,time,gzip,resource
R=Path.home()/'projects/mmd';BASE=Path.home()/'.local/share/mmd-q-ssd-20261221';D=BASE/'dot-samgrid-final-1222'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while x:=f.read(4<<20):h.update(x)
 return h.hexdigest()
def _scalar(x):
 if type(x).__module__.startswith('numpy') and getattr(x,'ndim',1)==0:return x.item()
 raise TypeError(type(x).__name__)
def save(p,x):
 z=json.dumps(x,default=_scalar,allow_nan=False,sort_keys=True,separators=(',',':')).encode();z=gzip.compress(z,mtime=0) if p.suffix=='.gz' else z
 if p.is_file():assert p.read_bytes()==z;return
 t=p.with_suffix('.part')
 with t.open('xb') as f:f.write(z);f.flush();os.fsync(f.fileno())
 t.rename(p)
def sel():
 src=BASE/'dot-exemplar-final-1222/blind-images.json';rows=json.loads(src.read_bytes());assert len(rows)==700
 h=lambda v:hashlib.sha256(('46:sam_grid:'+v).encode()).hexdigest()
 groups={}
 for r in rows:groups.setdefault(r['scene'],[]).append(r['file'])
 return [(s,min(groups[s],key=h)) for s in sorted(groups,key=h)[:8]]
def run():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python';os.chdir(R)
 dam=R/'runs/production/astra-guided-hard-plus2-lb-realhs-20261221a-source/sam-fusion-overlay-r1/packages'
 src=R/'.sam-envs/g1-411f0f1/sam2';sys.path[:0]=[str(dam),str(src)]
 import torch,cv2
 from sam2.build_sam import build_sam2
 from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
 torch.set_num_threads(2);cv2.setNumThreads(1);ck=R/'weights/sam2.1_hiera_large.pt';assert sha(ck)=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
 tic=time.monotonic();model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(ck),device='cpu',apply_postprocessing=False)
 G=SAM2AutomaticMaskGenerator(model,points_per_side=16,points_per_batch=4,pred_iou_thresh=.8,stability_score_thresh=.95,box_nms_thresh=.7,crop_n_layers=0,output_mode='uncompressed_rle')
 print('loaded',time.monotonic()-tic,flush=True);all={}
 with torch.inference_mode():
  for s,name in sel():
   out=D/(Path(name).stem+'-masks.json.gz')
   if not out.is_file():
    st=time.monotonic();rgb=cv2.cvtColor(cv2.imread(str(R/'datasets/Train2000/visible'/name)),cv2.COLOR_BGR2RGB);z=G.generate(rgb)
    q=sorted(z,key=lambda v:(-v['predicted_iou']*v['stability_score'],-v['area'],*v['bbox']))[:100]
    save(out,{'s':s,'name':name,'all_masks':len(z),'masks':q,'wh':[rgb.shape[1],rgb.shape[0]]})
    print(name,len(z),'s',round(time.monotonic()-st,1),'RSS_MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
   all[name]=sha(out)
 save(D/'blind-mask-seal.json',{'rows':all,'classes_used':False,'old_boxes_used':False,'labels_used':False})
if __name__=='__main__':run()
