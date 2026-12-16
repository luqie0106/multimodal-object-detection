"""Authorized B700 text/positive-example comparison, no annotation reader."""
import contextlib
import io
import os
import time

from common import *
from PIL import Image
import torch
import sam3
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image import Sam3Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.box_ops import box_cxcywh_to_xyxy

def read_image(stem):
    root=ROOT/'datasets/Train2000/visible'
    files=[root/(stem+s) for s in ('.png','.jpg','.jpeg') if (root/(stem+s)).is_file()]
    assert len(files)==1, (stem,'unlabelled RGB identity')
    with Image.open(files[0]) as im:
        return im.convert('RGB')

def detect(model, proc, image_features, text_features, a, arm):
    prompt=model._get_dummy_prompt()
    if arm=='E':
        x,y,u,v=a
        coords=torch.tensor([(x+u)/2,(y+v)/2,u-x,v-y],device='cuda',dtype=torch.float32).view(1,1,4)
        prompt.append_boxes(coords,torch.ones((1,1),device='cuda',dtype=torch.bool))
    assert prompt.box_embeddings.shape[0]==int(arm=='E')
    out=model.forward_grounding(backbone_out={**image_features,**text_features},
                                 find_input=proc.find_stage,geometric_prompt=prompt,find_target=None)
    p=out['pred_logits'].sigmoid()
    presence=out['presence_logit_dec'].sigmoid().unsqueeze(1)
    q=(p*presence).squeeze(-1).float()
    corner=box_cxcywh_to_xyxy(out['pred_boxes']).float()
    assert q.ndim==2 and q.shape[0]==1 and corner.shape==(1,q.shape[1],4) and q.shape[1]>0
    finite=torch.isfinite(corner[0]).all(-1) & torch.isfinite(q[0])
    r=corner[0].clamp(0,1)
    valid=finite & ((r[:,2:]-r[:,:2])>0).all(-1)
    x,y,u,v=a
    # Compare GPU FP32 box coordinates without rounding the FP64 sealed example.
    # Sealed-prompt arithmetic for spatial exclusion is done on exact Python floats below.
    rs=r.detach().cpu().tolist(); qs=q[0].detach().cpu().tolist()
    valid_=valid.detach().cpu().tolist()
    permitted=[i for i,(z,g) in enumerate(zip(rs,valid_)) if g and
               (z[2]<=x or z[0]>=u or z[3]<=y or z[1]>=v)]
    eligible=[i for i in permitted if qs[i]>=.001]
    best=max(eligible,key=lambda i:qs[i],default=None)
    pair=None
    if best is not None:
        lx,ly,hx,hy=rs[best]
        pair=dict(query=best,box_xyxy=rs[best],xywh=[(lx+hx)/2,(ly+hy)/2,hx-lx,hy-ly],score=qs[best],
                  query_prob=float(p[0,best,0].item()),presence=float(presence.flatten()[0].item()))
    return dict(row=pair, query_count=len(qs), valid=sum(valid_),nonoverlap=len(permitted), eligible=len(eligible),
                finite=int(finite.sum().item()))

def main():
    began=time.monotonic()
    data=requests()
    module=Path(sam3.__file__).resolve().parent
    assert module.is_relative_to(GPU_ENV) and all(sha(module/n)==h for n,h in SRC_SHA.items())
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['HF_HUB_OFFLINE']=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.device_count()==1
    assert 'RTX 5050' in torch.cuda.get_device_name(0)
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,BUDGET['reserved']/total),0)
    # Check the official loader's result once; preserve official loading behavior.
    loader=torch.nn.Module.load_state_dict
    check=[]
    def observe(module, *args, **kwargs):
        ans=loader(module,*args,**kwargs)
        if isinstance(module,Sam3Image):
            names={k for k,v in module.named_parameters()}
            check.append(dict(missing=ans.missing_keys,unexpected=ans.unexpected_keys))
            assert not names.intersection(ans.missing_keys), 'checkpoint missing detector parameters'
        return ans
    torch.nn.Module.load_state_dict=observe
    try:
        model=build_sam3_image_model(device='cuda',checkpoint_path=str(CKPT),load_from_HF=False,
                                     enable_segmentation=True,enable_inst_interactivity=False,compile=False)
    finally:
        torch.nn.Module.load_state_dict=loader
    assert len(check)==1 and not model.training and model.inst_interactive_predictor is None
    assert model.geometry_encoder.boxes_pool_project is not None
    proc=Sam3Processor(model,resolution=1008,device='cuda')
    seen=[]
    def geometry(module,args,kw):
        g=kw['geo_prompt']
        seen.append((g.box_embeddings.shape[0],int(g.box_labels.sum().item())))
    handle=model.geometry_encoder.register_forward_pre_hook(geometry,with_kwargs=True)
    encoded=0; queries={k:0 for k in ARMS}; results={}; first_geometry=[]
    dline=float(os.environ['SIB_GPU_DEADLINE'])
    request_done=0
    start_work=time.monotonic()
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        text={i:model.backbone.forward_text([v],device='cuda') for i,v in enumerate(HUMAN)}
        torch.cuda.synchronize()
        for stem, jobs in data.items():
            results[stem]={'dims':None,'requests':{}}
            if not jobs:
                continue
            im=read_image(stem)
            state=proc.set_image(im)
            results[stem]['dims']=list(im.size)
            encoded+=1
            for k,x,y,u,v,_p in jobs:
                a=(x,y,u,v)
                sides={}
                for arm in ARMS:
                    before=len(seen)
                    sides[arm]=detect(model,proc,state['backbone_out'],text[k],a,arm)
                    if encoded<=8:
                        assert len(seen)==before+1 and seen[-1]==((1,1) if arm=='E' else (0,0))
                        first_geometry.append([arm,*seen[-1]])
                    queries[arm]+=1
                results[stem]['requests'][str(k)]=sides
                request_done+=1
            del state,im
            torch.cuda.synchronize()
            assert torch.cuda.max_memory_reserved()<=BUDGET['reserved'], 'reserved memory'
            assert time.monotonic()<dline
            if encoded==8:
                handle.remove()
            if encoded==32:
                spent=time.monotonic()-start_work
                factor=max((682-encoded)/encoded,(1366-request_done)/request_done)
                forecast=spent*factor*1.2+10
                ok=time.monotonic()+forecast<dline and time.monotonic()+forecast+600<float(os.environ['SIB_WALL_DEADLINE'])
                write('admission.json',dict(images=encoded,requests=request_done,model_load=check,
                       geometry_first8=first_geometry, first32_s=spent, estimated_remaining_gpu_s=forecast,
                       peak_reserved=torch.cuda.max_memory_reserved(),elapsed_s=time.monotonic()-began,
                       passed=ok,proposed_stems_retained=True))
                print('SIB1_ADMISSION',encoded,request_done,spent,forecast,ok,flush=True)
                assert ok, 'first32 resource admission'
            if encoded%100==0:
                print('SIB1_PCM',encoded,queries,round(time.monotonic()-began,2),flush=True)
    assert encoded==682 and request_done==1366 and len(results)==700 and queries=={'N':1366,'E':1366}
    write('native.json',dict(source=os.environ['FROZEN_SHA'],protocol=PROTOCOL,requests_sha=REQSHA,
           images=700, encoded=encoded, queries=queries, results=results, no_labels=True, original_class_list=HUMAN,
           elapsed_s=time.monotonic()-began, peak_reserved=torch.cuda.max_memory_reserved(),
           peak_allocated=torch.cuda.max_memory_allocated(),torch=torch.__version__))
    write('seal.json',dict(source=os.environ['FROZEN_SHA'], native_sha=sha(JOB/'native.json'),
                           request_sha=REQSHA, images=700, no_annotations=True, queries=queries))
    print("SIB1_NATIVE_SEALED",queries,flush=True)

if __name__=='__main__':
    main()
