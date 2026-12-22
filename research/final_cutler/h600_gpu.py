from cut_native import *
import statistics,json,gzip
def save(p,data):
 z=json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':')).encode();z=gzip.compress(z,mtime=0) if p.suffix=='.gz' else z
 if p.exists():assert z==p.read_bytes();return
 tmp=p.with_suffix('.part')
 with tmp.open('xb') as f:f.write(z);f.flush();os.fsync(f.fileno())
 tmp.rename(p)
H=D/'h600'
ROOT=R
def names():
 scope=R/'mmd_r38_r39_v16.json';assert sha(scope)=='9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986'
 sp=json.loads(scope.read_bytes())['manifest'];mf=R/sp['path'];assert sha(mf)==sp['sha256'];st=[Path(x.strip().replace(chr(92),'/')).stem for x in mf.read_text(encoding='utf-8-sig').splitlines() if x.strip()];assert len(set(st))==len(st)==600
 index={x.stem:x.name for x in (R/'datasets/Train2000/visible').iterdir()};return [index[k] for k in st]
def main():
 assert os.getenv('MMD_QUEUE_RUN_TOKEN') and 'mmd-training-queue.service' in Path('/proc/self/cgroup').read_text() and os.path.samefile('/proc/self/fd/'+os.environ['MMD_GPU_LOCK_FD'],R/'runs/ops/mmd-next-stage-20261209.gpu.lock')
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python'
 m,c=build()
 import torch,cv2
 import torch.nn.functional as F
 from detectron2.data.transforms import ResizeShortestEdge
 sys.path.insert(0,str(R/'runs/research/astra-profile-20261221a/source'));import detector as donor
 assert sha(Path(donor.__file__))=='c61a56839f4179cec6e79b4f2bd5c7bc2e74990ac1931c01bbb7a96bd0dd2858'
 p=BASE/'codex-new-boxes-1222/out/landing/epoch-10.pt';assert sha(p)=='17baea0a2458f251c775400399022716351eccea60b1395aa999975ba2af6b3e'
 ck=torch.load(p,map_location='cpu',weights_only=False);assert ck['steps']==700 and ck['epoch']==10
 W,b=[ck['model'][k].cuda() for k in ('O.cls.weight','O.cls.bias')];del ck;assert W.shape==(13,1024)
 p=R/'runs/research/astra-profile-cpu-20261221a/73cbd019.pth';assert sha(p)=='73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e'
 sm=donor.Profiles(p).eval().base.cuda();roi=sm.roi_heads;m=m.cuda().eval()
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 tr=ResizeShortestEdge([c.INPUT.MIN_SIZE_TEST]*2,c.INPUT.MAX_SIZE_TEST)
 H.mkdir(exist_ok=True);nat=H/'native';na=H/'raw';nat.mkdir(exist_ok=True);na.mkdir(exist_ok=True)
 ds=[];ids={};raw={};st=time.monotonic();reflections=0;total=0
 with torch.inference_mode():
  for idx,fn in enumerate(names()):
   r=na/(Path(fn).stem+'.json.gz');p=nat/r.name;ts=time.monotonic()
   if not r.exists():
    rgb=cv2.imread(str(R/'datasets/Train2000/visible'/fn))[:,:,::-1];hh,ww=rgb.shape[:2];xx=tr.get_transform(rgb).apply_image(rgb.copy())
    im=m.preprocess_image([{'image':torch.as_tensor(xx.transpose(2,0,1).copy()).float(),'height':hh,'width':ww}]);fm=m.backbone(im.tensor);pr,_=m.proposal_generator(im,fm,None);z=m.roi_heads._forward_box(fm,pr)[0];h,w=z.image_size
    bx=(z.pred_boxes.tensor/torch.tensor([w,h,w,h],device='cuda')).cpu().tolist();bb=[[float(s),*b] for s,b in zip(z.scores.tolist(),bx)];assert len(bb)<=100;save(r,{'name':fn,'wh':[ww,hh],'rows':bb});del im,fm,pr,z
   raw[fn]=sha(r)
   if not p.exists():
    z=load(r);ww,hh=z['wh'];xx=donor.image({'file_name':fn,'width':ww,'height':hh}).cuda();im,_=sm.transform([xx]);fm=sm.backbone(im.tensors);h,w=im.image_sizes[0];fac=torch.tensor([w,h,w,h],device='cuda')
    g=torch.tensor([q[1:] for q in z['rows']],dtype=torch.float,device='cuda').reshape(-1,4)*fac;sh=g.clone();sh[:,0],sh[:,2]=w-g[:,2],w-g[:,0]
    rpn=sm.rpn(im,fm)[0][0][:len(g)];assert len(rpn)==len(sh)==len(g) and torch.allclose(g[:,2]-g[:,0],sh[:,2]-sh[:,0],atol=.0002)
    out={}
    for a,bx in [('T',g),('S',sh),('F',rpn)]:
     if len(bx):
      ft=torch.cat([roi.box_head(v) for v in roi.box_roi_pool(fm,[bx],im.image_sizes).split(32)]);prob=F.linear(F.layer_norm(ft,(1024,)),W,b).softmax(-1)[:,1:];val,ix=prob.max(1);xy=bx/fac
      rows=sorted([[int(c),float(v),*box] for c,v,box in zip(ix.tolist(),val.tolist(),xy.tolist())],key=lambda k:(-k[1],k[0],*k[2:]))
      assert all(0<=c<12 and 0<=v<=1 and -1e-6<=x<X<=1.000001 and -1e-6<=y<Y<=1.000001 for c,v,x,y,X,Y in rows)
     else: rows=[]
     out[a]=rows
    assert all(len(row)==len(g) for row in out.values());save(p,out);ds.append(time.monotonic()-ts);total+=len(g);del im,fm,rpn
    if len(ds) in (1,32):save(H/(f'cuda-{len(ds)}-'+os.environ['MMD_QUEUE_RUN_TOKEN']+'.json'),{'n_new':len(ds),'rows_per_arm':total,'fixed_seats_and_reflection_checked':True,'median_s':statistics.median(ds),'ETA_minutes':statistics.median(ds)*(599-idx)/60,'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
    assert torch.cuda.max_memory_reserved() < int(7.6*2**30)
   ids[fn]=sha(p)
   if idx%32==0:print(idx+1,'sealed',round(time.monotonic()-st,2),flush=True)
 save(H/'native-seal.json',{'rows':ids,'raw':raw,'n':600,'GT_or_old_used':False,'donor_sha256':sha(D/'models/cutler_mrcnn_final.pth')})
 save(H/'gpu-complete.json',{'outcome':'CUTLER_NATIVE_BLIND_600','n':len(ids),'native_sha':sha(H/'native-seal.json'),'fusion_sha256':sha(Path(sys.executable)),'duration_s':time.monotonic()-st,'image_loop_s':sum(ds),'new_frames':len(ds),'gpu_reserved_peak_bytes':torch.cuda.max_memory_reserved(),'gpu_allocated_peak_bytes':torch.cuda.max_memory_allocated()})
if __name__=='__main__':main()
