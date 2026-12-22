"""Official Omni3D Detection, boxes and projections from the same forward. No per-frame old boxes."""
from view import *
import os,time,gzip,json,resource
ROOT=Path.home()/'projects/mmd';sys.path.insert(0,str(ROOT/'runs/research/dot62-detic-native-20261222a'));import detic_probe as ref
MAP={'pedestrian':0,'car':6,'bicycle':5,'lamp':8,'chair':3}
def save(p,data):
 z=json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':')).encode();z=gzip.compress(z,mtime=0) if p.suffix=='.gz' else z
 if p.exists():assert z==p.read_bytes();return
 tmp=p.with_suffix('.part')
 with tmp.open('xb') as f:f.write(z);f.flush();os.fsync(f.fileno())
 tmp.rename(p)
H=D/'h600'
R=ROOT
def names():
 scope=R/'mmd_r38_r39_v16.json';assert sha(scope)=='9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986'
 sp=json.loads(scope.read_bytes())['manifest'];mf=R/sp['path'];assert sha(mf)==sp['sha256'];st=[Path(x.strip().replace(chr(92),'/')).stem for x in mf.read_text(encoding='utf-8-sig').splitlines() if x.strip()];assert len(set(st))==len(st)==600
 index={x.stem:x.name for x in (R/'datasets/Train2000/visible').iterdir()};return [index[k] for k in st]
def main():
 assert os.getenv('MMD_QUEUE_RUN_TOKEN') and 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text() and os.path.samefile('/proc/self/fd/'+os.environ['MMD_GPU_LOCK_FD'],ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock')
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python'
 ref.lib_path();render()
 import torch,cv2,numpy as np
 from detectron2.config import get_cfg
 from detectron2.data.transforms import ResizeShortestEdge
 from cubercnn.config.config import get_cfg_defaults
 import cubercnn.modeling.backbone.dla
 from cubercnn.modeling.meta_arch.rcnn3d import build_model
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_properties(0).name;torch.set_num_threads(1);cv2.setNumThreads(1);z=D/'models';cfg=z/'cubercnn_DLA34_FPN.yaml';cats=z/'category_meta.json';ck=z/'cubercnn_DLA34_FPN.pth'
 assert sha(cfg)=='8cbc9fffd7460acd4dfb967acf28ae0ecb7285c86f90e57d20a02a697631c71f' and sha(cats)=='b4c4a697313decb1d2228fa9db516738861031024532e0c2a968a183b0d21ed9' and sha(ck)=='fb60a7ae8e9b54bfac3bb46082856e5f4a06e05f3bd4f58295900ce05e5171df'
 class_names=json.loads(cats.read_bytes())['thing_classes'];assert set(MAP)<=set(class_names);c=get_cfg();get_cfg_defaults(c);c.merge_from_file(str(cfg));c.MODEL.DEVICE='cuda';c.MODEL.WEIGHTS=str(ck);c.freeze()
 m=build_model(c).eval();weights=torch.load(ck,weights_only=True,map_location='cpu');s=weights.get('model',weights);q=m.load_state_dict(s,strict=False);print('readback',len(s),len(m.state_dict()),q,flush=True)
 assert not q.missing_keys and all(k in ('pixel_mean','pixel_std') or k.startswith('proposal_generator.anchor_generator.cell_anchors.') for k in q.unexpected_keys)
 tr=ResizeShortestEdge([c.INPUT.MIN_SIZE_TEST]*2,c.INPUT.MAX_SIZE_TEST);assert c.INPUT.FORMAT=='BGR';n=600;roster=[{'file':k} for k in names()];H.mkdir(exist_ok=True);out=H/'native';out.mkdir(exist_ok=True);start=time.monotonic();ledger={};ds=[]
 with torch.inference_mode():
  for row in roster:
   name=row['file'];f=out/(Path(name).stem+'.json.gz')
   if not f.is_file():
    ts=time.monotonic();rgb=cv2.imread(str(ROOT/'datasets/Train2000/visible'/name));h,w=rgb.shape[:2];foc=2*h
    K=np.array([[foc,0,w/2],[0,foc,h/2],[0,0,1]],dtype=np.float32);im=tr.get_transform(rgb).apply_image(rgb);batch=[{'image':torch.as_tensor(im.transpose(2,0,1).copy()).float(),'height':h,'width':w,'K':K}];r=m(batch)[0]['instances'].to('cpu');rows=[];nonpositive=0
    for ci,conf,b,verts in (zip(r.pred_classes.tolist(),r.scores.tolist(),r.pred_boxes.tensor,r.pred_bbox3D) if len(r) else ()):
     nm=class_names[ci]
     if nm not in MAP:continue
     box=(b/torch.tensor([w,h,w,h])).clamp(0,1).tolist();coords=verts@torch.from_numpy(K).T
     if (coords[:,2]<=0).any():part=None;nonpositive+=1
     else:
      xy=coords[:,:2]/coords[:,2:];part=(torch.cat([xy.min(0).values,xy.max(0).values])/torch.tensor([w,h,w,h])).clamp(0,1).tolist()
     rows.append([MAP[nm],conf,box,part])
    save(f,{'name':name,'wh':[w,h],'all':len(r),'nonpositive':nonpositive,'rows':rows});print(name,len(r),len(rows),nonpositive,round(time.monotonic()-start,2),flush=True)
    torch.cuda.synchronize();ds.append(time.monotonic()-ts);assert torch.cuda.max_memory_reserved() < int(7.6*2**30)
    if len(ds) in (1,32):
     import statistics
     save(H/(f'cuda-{len(ds)}-'+os.environ['MMD_QUEUE_RUN_TOKEN']+'.json'),{'new_frames':len(ds),'median_seconds':statistics.median(ds),'estimate_min':(time.monotonic()-start+(599-len(ledger))*statistics.median(ds))/60,'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
   ledger[name]=sha(f)
 save(H/'native-seal.json',{'n':n,'rows':ledger,'mapped':MAP,'focal_assumption':'official demo f=2h and centered principal point, not calibrated','donor':sha(ck),'GT_or_old_used':False});print('peakMiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
 save(H/'gpu-complete.json',{'outcome':'OMNI3D_NATIVE_BLIND_600','n':len(ledger),'native_sha':sha(H/'native-seal.json'),'duration_s':time.monotonic()-start,'gpu_allocated_peak_bytes':torch.cuda.max_memory_allocated(),'gpu_reserved_peak_bytes':torch.cuda.max_memory_reserved(),'new_forward_frames':len(ds),'image_loop_s':sum(ds)})
if __name__=='__main__':main()
