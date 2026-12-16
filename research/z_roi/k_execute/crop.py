"""Frozen H600 maturity: native RGB inference only for the one selected K window."""
import gzip,json,os,sys,time
from pathlib import Path
from collections import Counter
import importlib.util

import numpy as np
import torch

from contract import *


def load_source():
 p=published_b_source(FWD_SRC/'forward.py',FWD_SRC/'ready.json')
 q=published_b_source(FWD_SRC/'common.py',FWD_SRC/'ready.json')
 assert q.is_file()
 sys.path.insert(0,str(FWD_SRC))
 spec=importlib.util.spec_from_file_location('frozen_zroi_forward',p);o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
 return o


def run():
 f=load_source()
 proof=read(JOB/'identity.json')
 for p in (CK,CFG,F,ANN,UP/'engine/edgecrafter/decoder.py',UP/'engine/edgecrafter/utils.py'):
  assert stamp(p)==proof['verified'][str(p)]['stat']
 assert proof['metadata_sha']==sha(JOB/'metadata.json') and proof['window_sha']==sha(JOB/'windows.json')
 assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 torch.cuda.set_per_process_memory_fraction(LIMIT['reserved']/torch.cuda.get_device_properties(0).total_memory)
 sys.path[:0]=[str(UP),str(RR/'c3r-20261214a/formal'),str(ROOT)]
 from engine.core import YAMLConfig
 from engine.edgecrafter import decoder
 from ecdet_adapter import native_to_rows
 assert Path(decoder.__file__).resolve()==(UP/'engine/edgecrafter/decoder.py').resolve()
 cfg=YAMLConfig(str(CFG),device='cuda',resume=None,tuning=None)
 ops=cfg.yaml_cfg['val_dataloader']['dataset']
 assert Path(ops['img_folder']).resolve()==RGB.resolve()
 steps=ops['transforms']['ops']
 assert [s['type'] for s in steps]==['Resize','ConvertPILImage','Normalize']
 assert tuple(steps[0]['size'])==(1024,1024) and steps[1].get('scale',True) and steps[1].get('dtype','float32')=='float32'
 assert tuple(steps[2]['mean'])==f.MEAN and tuple(steps[2]['std'])==f.STD
 ops['ann_file']=str(JOB/'metadata.json')
 frames=read(JOB/'metadata.json')['images'];ds=cfg.val_dataloader.dataset
 ix={j:i for i,j in enumerate(ds.ids)}
 assert len(ix)==600 and set(ix)=={r['id'] for r in frames}
 model=cfg.model;post=cfg.postprocessor.eval().cuda()
 c=torch.load(CK,map_location='cpu',weights_only=False)
 assert c['last_epoch']==49 and c['ema']['updates']==35000
 model.load_state_dict(c['ema']['module'],strict=True);del c
 model.requires_grad_(False).eval().cuda()
 assert model.decoder.decoder.eval_idx==3 and not model.decoder.learn_query_content
 assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss and not post.remap_mscoco_category
 for frame in frames[:8]:
  im=f.getim(frame);t,out=ds[ix[frame['id']]]
  assert tuple(out['orig_size'].tolist())==(frame['width'],frame['height']) and int(out['image_id'])==frame['id']
  assert torch.equal(t,f.tensor(im))
  assert torch.equal(t,f.tensor(im.crop((0,0,frame['width'],frame['height']))))
 plan=read(JOB/'windows.json');n=plan['routed'];assert 0<n<=600
 reserved=0; par=[];tick0=None;ct=0; rejects=Counter()
 M=time.monotonic;gpuend=float(os.environ['K_GPU_DEADLINE']);wallend=float(os.environ['K_WALL_DEADLINE'])
 cg=Path(os.environ['K_CGROUP']);cpu0=float(os.environ['K_CPU0'])
 def cpu():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6-cpu0
 b=JOB/'crops-incomplete.jsonl.gz'
 with torch.inference_mode(), gzip.open(b,'wt',compresslevel=1) as out:
  for frame in frames:
   name=Path(frame['file_name']).stem; v=plan['frames'][name]
   if v is None:continue
   a=f.getim(frame);w,h=a.size;win=v['window']
   image=a.crop(win);cw,ch=image.size
   assert cw==win[2]-win[0] and ch==win[3]-win[1]
   x=f.tensor(image).unsqueeze(0).cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):y=model(x)
   p,flat=f.rows(y,post,cw,ch)
   rr=[]
   for i,(lab,xy,score) in enumerate(zip(p['labels'].cpu().tolist(),p['boxes'].cpu().tolist(),p['scores'].cpu().tolist())):
    r,c=f.convert(w,h,win,lab,xy,score);assert flat[i]%12==lab
    rr.append([flat[i],xy,score,r,c])
   assert len(rr)==len(set(flat))==300
   ct+=1
   if ct<=8:
    m=np.array(native_to_rows(p,cw,ch)).reshape(-1,6)
    z=[f.convert(cw,ch,(0,0,cw,ch),lab,xy,score)[0]
       for lab,xy,score in zip(p['labels'].cpu().tolist(),p['boxes'].cpu().tolist(),p['scores'].cpu().tolist())]
    val=np.array([r for r in z if r is not None]).reshape(-1,6)
    assert val.shape==m.shape;ae=float(np.abs(val-m).max(initial=0))
    assert ae<=2*np.finfo(np.float32).eps
    par.append(ae)
   out.write(json.dumps([name,rr],allow_nan=False,separators=(',',':'))+'\n')
   rejects.update(x[-1] for x in rr)
   now=M();reserved=torch.cuda.max_memory_reserved()
   assert reserved<=LIMIT['reserved'] and now+1<gpuend
   if ct==min(8,n):
    tick0=(now,cpu())
    write(JOB/'parity.json',dict(original_image_tensors=8,model_forwards_on_whole_images=0,
          native_crop_post_rows_images=len(par),max_post_error=max(par),identity_mode='fixed mature EMA and native post'))
   if ct==min(32,n):
    base=max(1,ct-8)
    dur=(now-tick0[0])*(n-ct)/base*1.2+12
    cst=(cpu()-tick0[1])*(n-ct)/base*1.2+12
    left=gpuend-now;cl=LIMIT['cpu_s']-cpu();wl=wallend-now
    z=dict(images=ct,projected_crop_wall_remaining=dur,projected_crop_cpu_remaining=cst,
           reserved=reserved,gpu_s_remaining=left,cpu_s_remaining=cl,wall_s_remaining=wl,
           passed=dur<left and cst+180<cl and dur+210<wl)
    write(JOB/'admission.json',z);print('ADMITTED',z,flush=True)
    assert z['passed'],'remaining compute safety gate'
   if ct%100==0: print('K_ROI_PROGRESS',ct,'of',n,flush=True)
 assert ct==n and ct<=600
 b.rename(JOB/'crops.jsonl.gz')
 write(JOB/'forward.json',dict(images=600,actual_roi_forwards=ct,whole_image_forwards=0,reserved_peak=reserved,
       crop_sha=sha(JOB/'crops.jsonl.gz'),window_sha=proof['window_sha'],local_status=dict(rejects)))


if __name__=='__main__':run()
