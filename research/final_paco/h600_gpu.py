"""R5-only; one official GPU forward writes all native mapped whole/part predictions, no labels."""
from native import *
import subprocess,statistics,math
H=D/'h600';O=H/'native';R=ROOT
def names():
 scope=R/'mmd_r38_r39_v16.json';assert sha(scope)=='9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986'
 spec=load(scope)['manifest'];p=R/spec['path'];assert sha(p)==spec['sha256'];st=[Path(x.strip().replace(chr(92),'/')).stem for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()];assert len(set(st))==len(st)==600
 reg={x.stem:x.name for x in (R/'datasets/Train2000/visible').iterdir()};return [reg[s] for s in st]
def run():
 assert Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python' and Path.cwd()==R and os.getenv('CUDA_VISIBLE_DEVICES')=='0' and os.getenv('MMD_QUEUE_RUN_TOKEN') and 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text();assert os.path.samefile('/proc/self/fd/'+os.environ['MMD_GPU_LOCK_FD'],R/'runs/ops/mmd-next-stage-20261209.gpu.lock')
 H.mkdir(exist_ok=True);O.mkdir(exist_ok=True);uid=os.environ['MMD_QUEUE_RUN_TOKEN'];t0=time.monotonic();cat=load(D/'category-map.json');assert len(cat)==531
 m,meta=build();import torch,cv2;from detectron2.data.transforms import ResizeShortestEdge
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;cv2.setNumThreads(1)
 assert torch.cuda.is_available() and '5050' in torch.cuda.get_device_properties(0).name;m.cuda().eval();tr=ResizeShortestEdge([1024,1024],1024);dur=[];seen={};imgs=names()
 with torch.inference_mode():
  for n,im in enumerate(imgs):
   p=O/(Path(im).stem+'.json.gz')
   if not p.exists():
    tt=time.monotonic();bgr=cv2.imread(str(R/'datasets/Train2000/visible'/im));h,w=bgr.shape[:2];x=tr.get_transform(bgr).apply_image(bgr);data=[{'image':torch.as_tensor(x.astype('float32').transpose(2,0,1).copy()).cuda(),'height':h,'width':w}]
    ii=m.preprocess_image(data);ff=m.backbone(ii.tensor);pp,_=m.proposal_generator(ii,ff,None);zz=m.roi_heads._forward_box(ff,pp)[0];hh,ww=zz.image_size;rows=[]
    for c,bb,s in zip(zz.pred_classes.tolist(),zz.pred_boxes.tensor.tolist(),zz.scores.tolist()):
     typ=cat[c]
     if typ.split(':')[0] in MAP:rows.append([typ,s,bb[0]/ww,bb[1]/hh,bb[2]/ww,bb[3]/hh])
    assert len(zz)<=300 and all(math.isfinite(a) for q in rows for a in q[1:]);save(p,{'name':im,'wh':[w,h],'all_rows':len(zz),'all_proposals':len(pp[0]),'kept_whole_or_part':rows});torch.cuda.synchronize();dur.append(time.monotonic()-tt)
    if len(dur) in (1,32):
     d={'completed':n+1,'process_frames':len(dur),'sample_s':dur[-1],'median_s':statistics.median(dur),'current_run_planned_minutes':(time.monotonic()-t0+(599-n)*statistics.median(dur))/60,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'sha_of_latest':sha(p)};save(H/(f'cuda-{len(dur)}-'+uid+'.json'),d);print('real CUDA',d,flush=True)
    assert torch.cuda.max_memory_reserved()<int(7.6*2**30), 'reserved cap'
   seen[im]=sha(p)
 assert len(seen)==600
 save(H/'native-seal.json',{'rows':seen,'labels_read':False,'donor':meta['donor_sha'],'n':600,'config':'official LSJ R50-FPN float32 long side 1024; single unflipped image, raw 300 before mapping','mapping':MAP,'fit':sha(D/'fit.json')})
 save(H/'gpu-complete.json',{'outcome':'PACO_NATIVE_BLIND_600','run':uid,'native_sha':sha(H/'native-seal.json'),'readback':True,'duration_s':time.monotonic()-t0,'real_forward_n':len(dur),'image_loop_s':sum(dur),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
if __name__=='__main__':run()
