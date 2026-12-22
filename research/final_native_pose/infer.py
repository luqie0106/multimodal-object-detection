"""One full image, one forward; unchanged joints shared by true vs quarter-turn affinity fields."""
from freeze import *
import time,resource
UP='d23c284b09acf27a163e1febd511e7482cac25ed'
def run():
 assert Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python' and os.getenv('CUDA_VISIBLE_DEVICES')==''
 maps=D/'upstream';sys.path.insert(0,str(maps))
 import numpy as np,torch,cv2
 from models.with_mobilenet import PoseEstimationWithMobileNet
 from modules.keypoints import extract_keypoints,group_keypoints,BODY_PARTS_PAF_IDS
 torch.set_num_threads(1);cv2.setNumThreads(1)
 net=PoseEstimationWithMobileNet().eval()
 f=D/'checkpoint_iter_370000.pth';ck=torch.load(f,map_location='cpu',weights_only=True);state=ck['state_dict'];target=net.state_dict();dropped=set(state)-set(target)
 assert all(i.startswith(('refinement_stages.1.','refinement_stages.2.')) for i in dropped) and all(n in state and state[n].shape==t.shape for n,t in target.items())
 net.load_state_dict({n:state[n] for n in target},strict=True);del ck,state,target
 t=time.monotonic();meta={'source_commit':UP,'weight_sha':sha(f),'source':{n:sha(maps/n) for n in ('models/with_mobilenet.py','modules/conv.py','modules/keypoints.py')},'donor_extra_official_train_refinement_tensors':len(dropped),'official_demo_refinement_stages':1,'parameters':sum(p.numel() for p in net.parameters())}
 assert len(set(i for a in BODY_PARTS_PAF_IDS for i in a))==38
 for tag in ('A','B'):
  rec={};q=D/tag;q.mkdir(exist_ok=True)
  for r in load(D/('roster-'+tag+'.json')):
   p=q/(Path(r['file']).stem+'.json')
   if not p.exists():
    x=cv2.imread(str(R/'datasets/Train2000/visible'/r['file']));H,W=x.shape[:2];s=368/H;im=cv2.resize(x,(0,0),fx=s,fy=s,interpolation=cv2.INTER_LINEAR);hh,ww=im.shape[:2];im=(im.astype(np.float32)-128)/256
    ph=(-hh)%8;pw=(-ww)%8;dy=ph//2;dx=pw//2;im=cv2.copyMakeBorder(im,dy,ph-dy,dx,pw-dx,cv2.BORDER_CONSTANT,value=(0,0,0))
    with torch.inference_mode():o=net(torch.from_numpy(im).permute(2,0,1)[None])
    heat,paf=[cv2.resize(t[0].numpy().transpose(1,2,0),(0,0),fx=4,fy=4,interpolation=cv2.INTER_CUBIC) for t in o[-2:]]
    rotated=paf.copy()
    for u,v in BODY_PARTS_PAF_IDS:rotated[:,:,u]=-paf[:,:,v];rotated[:,:,v]=paf[:,:,u]
    keys=[];total=0
    for j in range(18):total+=extract_keypoints(heat[:,:,j].copy(),keys,total)
    arms={}
    for k,m in [('T',paf),('S',rotated)]:
     e,pt=group_keypoints(keys,m);rows=[]
     for f0 in e:
      pts=pt[[int(a) for a in f0[:-2] if a>=0],:2].copy()
      pts[:,0]=(pts[:,0]*2-dx)/s/W;pts[:,1]=(pts[:,1]*2-dy)/s/H
      b=[*pts.min(0).tolist(),*pts.max(0).tolist()]
      if (b[2]-b[0])*W<2 or (b[3]-b[1])*H<2:continue
      rows.append({'box':b,'count':int(f0[-1]),'confidence':float(f0[-2])})
     arms[k]=sorted(rows,key=lambda a:(-a['confidence'],*a['box']))[:100]
    save(p,{'file':r['file'],'wh':[W,H],'arms':arms,'joint_candidates':total})
   rec[r['file']]=sha(p)
  save(D/(tag+'-seal.json'),{'files':rec,'model':meta,'used_gt':False,'used_detector_proposals':False,'cpu_only':True})
  print(tag,len(rec),'seconds',round(time.monotonic()-t,1),'peak_MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
if __name__=='__main__':run()
