"""Official CutLER checkpoint; true discovery native detections with no MMD/old-box input."""
import sys,os,time,resource
from pathlib import Path
BASE=Path.home()/'.local/share/mmd-q-ssd-20261221';R=Path.home()/'projects/mmd';D=BASE/'dot-cutler-final-1222'
sys.path.insert(0,str(BASE/'dot-paco-final-1222'));import native as shared
sha,save,load=shared.sha,shared.save,shared.load
def roster(n):return load(BASE/'dot-pose-final-1222/roster-B.json')[:n]
def build():
 shared.ref.lib_path()
 import torch,cv2
 from detectron2.config import get_cfg
 from detectron2.modeling import build_model
 torch.set_num_threads(1);cv2.setNumThreads(1)
 c=get_cfg();assert sha(D/'base.yaml')=='95306a7335903880e35b8c919a7daad1d8ce4b2c926a69506be1c7116a0799d7';c.merge_from_file(str(D/'base.yaml'))
 c.MODEL.DEVICE='cpu';c.MODEL.MASK_ON=True;c.MODEL.RESNETS.NORM='SyncBN';c.MODEL.FPN.NORM='SyncBN';c.MODEL.RESNETS.STRIDE_IN_1X1=False;c.MODEL.BACKBONE.FREEZE_AT=0;c.MODEL.ROI_HEADS.NUM_CLASSES=1;c.MODEL.ROI_HEADS.SCORE_THRESH_TEST=0.;c.MODEL.RPN.NMS_THRESH=.65;c.INPUT.FORMAT='RGB';c.MODEL.PIXEL_MEAN=[123.675,116.280,103.530];c.MODEL.PIXEL_STD=[58.395,57.120,57.375];c.freeze()
 ck=D/'models/cutler_mrcnn_final.pth';assert sha(ck)=='ce565f88d416e7ec8dc3ab348e72d79ddfd4cb9a3ac2675262b2f648fc5c9aac'
 m=build_model(c).eval();s=torch.load(ck,weights_only=True,map_location='cpu')['model'];print('native target/donor',len(m.state_dict()),len(s),flush=True);m.load_state_dict(s,strict=True)
 return m,c
def main():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python'
 m,c=build();import cv2,torch
 from detectron2.data.transforms import ResizeShortestEdge
 tr=ResizeShortestEdge([c.INPUT.MIN_SIZE_TEST]*2,c.INPUT.MAX_SIZE_TEST)
 n=int(sys.argv[1]);(D/'native').mkdir(exist_ok=True);seals={};start=time.monotonic()
 with torch.inference_mode():
  for r in roster(n):
   name=r['file'];p=D/'native'/(Path(name).stem+'.json.gz')
   if not p.exists():
    rgb=cv2.imread(str(R/'datasets/Train2000/visible'/name))[:,:,::-1];h,w=rgb.shape[:2];x=tr.get_transform(rgb).apply_image(rgb.copy());inps=[{'image':torch.as_tensor(x.transpose(2,0,1).copy()).float(),'height':h,'width':w}];im=m.preprocess_image(inps);fm=m.backbone(im.tensor);pr,_=m.proposal_generator(im,fm,None);z=m.roi_heads._forward_box(fm,pr)[0];hh,ww=z.image_size;bb=z.pred_boxes.tensor/torch.tensor([ww,hh,ww,hh]);rows=[[float(s),*b] for s,b in zip(z.scores,bb.tolist())];assert len(rows)<=100
    save(p,{'file':name,'wh':[w,h],'rows':rows,'n_rpn':len(pr[0])});print(name,len(rows),round(time.monotonic()-start,2),flush=True)
   seals[name]=sha(p)
 save(D/f'blind-native-{n}.json',{'seal':seals,'n':n,'sha256_donor':sha(D/'models/cutler_mrcnn_final.pth'),'uses_GT_or_mature_boxes':False})
 print('peakMiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
if __name__=='__main__':main()
