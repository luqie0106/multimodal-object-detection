"""Offline native exporter for the three frozen parents; external weights and official images required."""
import argparse,hashlib,json,gzip,sys
from pathlib import Path
from copy import deepcopy

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',choices=['C3','Best','Final'],required=True)
 p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--test-root',type=Path,required=True)
 p.add_argument('--identity',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 here=Path(__file__).resolve().parent;record=json.loads((here/'model_records.json').read_text())[a.parent]
 assert sha(a.checkpoint)==record['checkpoint_sha256'] and not a.output.exists()
 assert sha(a.identity)=='247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931'
 identity=json.loads(a.identity.read_text());ids=identity['official_visible_ids']
 sys.path[:0]=[str(here),str(here/'vendor/deimv2')]
 import torch
 from PIL import Image
 import r12_deim_transforms
 r12_deim_transforms.install()
 if a.parent!='C3':import deimv2_rgbir_model
 from engine.core import YAMLConfig
 from engine.data.transforms import Compose
 cfg=YAMLConfig(str(here/'configs'/('C3.yml' if a.parent=='C3' else 'Round8.yml')))
 cfg.tuning=cfg.resume=None;ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 model=cfg.model.cpu().eval();model.load_state_dict(ck['ema']['module'],strict=True);h=hashlib.sha256()
 for n,t in model.state_dict().items():
  b=t.detach().contiguous().numpy().tobytes();assert b==ck['ema']['module'][n].detach().cpu().contiguous().numpy().tobytes()
  assert not t.is_floating_point() or t.dtype==torch.float32
  h.update(n.encode());h.update(b)
 assert h.hexdigest()==record['loaded_ema_sha256'];del ck
 torch.set_num_threads(4)
 if a.parent!='C3':torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 model=model.cuda();post=cfg.postprocessor.cuda();assert post.num_top_queries==300 and not post.deploy_mode
 transform=Compose(deepcopy(cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']))
 a.output.mkdir(parents=True);rows={}
 with torch.inference_mode():
  for name in ids:
   path=a.test_root/name;assert sha(path)==identity['files'][name]['sha256']
   with Image.open(path) as im:rgb=im.convert('RGB')
   w,h=rgb.size;target={}
   if a.parent!='C3':
    irname='infrared/'+Path(name).name;path=a.test_root/irname;assert sha(path)==identity['files'][irname]['sha256']
    with Image.open(path) as im:target['ir']=im.convert('RGB')
    assert target['ir'].size==rgb.size
   x,_,_=transform(rgb,target,None);size=[[w,h]] if a.parent=='C3' else [[float(w),float(h)]]
   pred=post(model(x.as_subclass(torch.Tensor).unsqueeze(0).cuda()),torch.tensor(size,device='cuda'))[0]
   output=[]
   for lab,box,score in zip(pred['labels'].tolist(),pred['boxes'].tolist(),pred['scores'].tolist()):
    x1,y1,x2,y2=[min(1.,max(0.,v/s)) for v,s in zip(box,(w,h,w,h))]
    if x2>x1 and y2>y1:output.append([int(lab),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,float(score)])
   rows[Path(name).stem]=output
 with gzip.open(a.output/'candidates.json.gz','wt') as f:json.dump(rows,f,allow_nan=False)
 (a.output/'identity.json').write_text(json.dumps(dict(parent=a.parent,checkpoint_sha256=sha(a.checkpoint),candidate_sha256=sha(a.output/'candidates.json.gz'),images=len(rows),contract=record['contract']),indent=2))
 print('Completed native export',a.parent,len(rows))
if __name__=='__main__':main()
