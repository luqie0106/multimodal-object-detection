"""One RGB ECDet1400 K crop per eligible official image, no whole-image forward."""
import collections,gzip,importlib.util,json,os,sys,time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2
from sealed import *


def run():
 fw=FWD/'forward.py'
 check=read(FWD/'ready.json')['files_sha256']
 assert check['forward.py']==sha(fw) and check['common.py']==sha(FWD/'common.py')
 sys.path.insert(0,str(FWD))
 spec=importlib.util.spec_from_file_location("prior_k_forward",fw);src=importlib.util.module_from_spec(spec);spec.loader.exec_module(src)
 p=read(RUN/'anchor_fusion.json'); assert p['original_s0_exact_images']==1000 and p['anchor_sha']==ANCHOR
 pl=read(RUN/'windows.json');h=sha(RUN/'windows.json'); assert 0<pl['routed']<=1000 and pl['candidate_sha']==DONOR['candidate_sha256']
 assert sha(CK)==pl['checkpoint_sha'] and sha(CFG)==DONOR['config_sha256']
 assert sha(UP/'engine/edgecrafter/decoder.py')=='78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef'
 assert sha(UP/'engine/edgecrafter/utils.py')=='aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929'
 assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
 FORMAL=RR/'c3r-20261214a/formal'
 sys.path[:0]=[str(UP),str(FORMAL),str(ROOT)]
 from engine.core import YAMLConfig
 from engine.edgecrafter import decoder
 from ecdet_adapter import native_to_rows
 assert Path(decoder.__file__).resolve()==(UP/'engine/edgecrafter/decoder.py').resolve()
 cfg=YAMLConfig(str(CFG),device='cuda',resume=None,tuning=None)
 ops=cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
 assert [x['type'] for x in ops]==['Resize','ConvertPILImage','Normalize']
 assert tuple(ops[0]['size'])==(1024,1024) and ops[1].get('scale',True) and ops[1].get('dtype','float32')=='float32'
 assert tuple(ops[2]['mean'])==src.MEAN and tuple(ops[2]['std'])==src.STD
 # Instantiate transforms only, never a label-dependent dataset.
 from engine.data.transforms._transforms import ConvertPILImage
 transform=v2.Compose([v2.Resize((1024,1024)),ConvertPILImage(dtype='float32',scale=True),
                       v2.Normalize(src.MEAN,src.STD)])
 model=cfg.model;post=cfg.postprocessor.eval().cuda()
 state=torch.load(CK,map_location='cpu',weights_only=False)
 assert state['ema']['updates']==35000 and state['last_epoch']==49
 model.load_state_dict(state['ema']['module'],strict=True);del state
 model.requires_grad_(False).eval().cuda()
 assert post.num_classes==12 and post.num_top_queries==300 and not post.remap_mscoco_category and post.use_focal_loss
 assert model.decoder.decoder.eval_idx==3 and not model.decoder.learn_query_content
 now=time.monotonic; t0=now();dl=float(os.environ['K_STAGE_DEADLINE']);ct=0;gmem=0;reject=collections.Counter()
 parity=[];t8=None
 temp=RUN/'crops-incomplete.jsonl.gz'
 with torch.inference_mode(),gzip.open(temp,'wt',compresslevel=1) as out:
  for stem,p in pl['frames'].items():
   if p is None:continue
   fn=TEST/pl['official_names'][stem]
   assert stamp(fn)==pl['files_verified'][stem] and fn.resolve().is_relative_to(TEST.resolve())
   with Image.open(fn) as raw:
    assert list(raw.size)==pl['dimensions'][stem]
    im=raw.convert('RGB')
   w,h0=im.size;win=p['window'];img=im.crop(win);cw,ch=img.size
   assert (cw,ch)==(win[2]-win[0],win[3]-win[1])
   x=src.tensor(img)
   if ct<8:
    assert torch.equal(src.tensor(im),transform(im)) and torch.equal(x,transform(img))
   with torch.autocast('cuda',dtype=torch.bfloat16):y=model(x[None].cuda())
   rr,flat=src.rows(y,post,cw,ch)
   labels=rr['labels'].cpu().tolist();boxes=rr['boxes'].cpu().tolist();scores=rr['scores'].cpu().tolist()
   assert len(set(flat))==300
   ct+=1
   if ct<=8:
    expected=np.asarray(native_to_rows(rr,cw,ch)).reshape(-1,6)
    inv=[src.convert(cw,ch,(0,0,cw,ch),lab,xy,p)[0] for lab,xy,p in zip(labels,boxes,scores)]
    got=np.asarray([r for r in inv if r is not None]).reshape(-1,6)
    assert got.shape==expected.shape and (v:=float(np.abs(got-expected).max(initial=0)))<=2*np.finfo(np.float32).eps
    parity.append(v)
   packing=[]
   for i,(lab,xy,p) in enumerate(zip(labels,boxes,scores)):
    r,tag=src.convert(w,h0,win,lab,xy,p);assert flat[i]%12==lab
    packing.append([flat[i],xy,r,tag]);reject[tag]+=1
   out.write(json.dumps([stem,packing],allow_nan=False,separators=(',',':'))+'\n')
   gmem=torch.cuda.max_memory_reserved()
   assert gmem<=4<<30 and now()+1<dl
   if ct==min(8,pl['routed']):t8=now()
   if ct==min(32,pl['routed']):
    rem=dl-now();proj=(now()-t8)/max(1,ct-8)*(pl['routed']-ct)*1.2+12
    z=dict(passed=proj<rem,prefix=ct,total_eligible=pl['routed'],remaining_s=rem,projected_s=proj,
           fp32_post_max_abs=max(parity),reserved=gmem)
    atomic(RUN/'crop_admission.json',z);print('K_FIRST_BATCH',z,flush=True)
    assert z['passed'],'K hard forecast'
   if ct%100==0:print('K_CROPS',ct,'of',pl['routed'],flush=True)
 assert ct==pl['routed'] and ct<=1000
 temp.rename(RUN/'crops.jsonl.gz')
 atomic(RUN/'crop.json',dict(roi_forwards=ct,full_frame_forwards=0,total_images=1000,crop_sha=sha(RUN/'crops.jsonl.gz'),
       window_sha=h,checkpoint=pl['checkpoint_sha'],source=pl['candidate_sha'],peak_reserved_bytes=gmem,
       local_candidates=dict(reject),resource_wall_from_network_ready=now()-t0,maximum_input_post_error=max(parity)))


if __name__=='__main__':run()
