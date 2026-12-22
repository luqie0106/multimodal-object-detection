"""Official OmDet Zero-training candidate sensor. No GT *coordinates* before sealing outputs."""
import argparse, json, os, resource, statistics, sys, time
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
ART=Path.home()/'.local/share/mmd-q-ssd-20261221/omdet-native-20261222a/official-hf'
SHA='439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd'
REV='0baefcd002897ce30b1f5e840591fe0e7b99d3fb'
PY=Path.home()/'miniconda3/envs/fusion/bin/python'
CLASSES=('person','boat','animal','chair','signboard','bicycle','car','sports ball','lighting fixture','trash can','drone','tricycle')
TASK='Detect ' + ', '.join(CLASSES) + '.'
# Frozen one-to-one map to the 12 label definitions. Chair/lighting are semantic subsets.
from omdet_core import frames, need, emit, pin

PINS={'config.json':'c0d6546428c6dd7e72d9c8e2123cdd7ff24925dfbff9b535b66cd2f19ca65c46',
      'merges.txt':'9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a',
      'preprocessor_config.json':'cc6c8ac92ba1a8a62065f3439ebb58f01e4895fa038901e1df14c3427a617e23',
      'special_tokens_map.json':'2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e',
      'tokenizer_config.json':'e27c4dfb5e3f95e39968080f024ad7fd8f11709acfd0b9ae669285bbedc5fad3',
      'vocab.json':'e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349'}

def model(cuda):
    deps=ROOT/'runs/ops/deps-transformers-4.55.4-20261217/py'
    pure=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a/tx-pure'
    sys.path[:0]=[str(deps),str(pure)]
    import torch, torchvision, transformers
    from transformers import AutoProcessor, OmDetTurboConfig, OmDetTurboForObjectDetection
    need(transformers.__version__=='4.55.4','same source exact offline')
    p=ART/'model.safetensors'
    need(p.stat().st_size==461822656,'official bytes')
    pin(p,SHA)
    for name,expect in PINS.items():pin(ART/name,expect)
    cfg=OmDetTurboConfig.from_pretrained(ART,local_files_only=True)
    cfg.disable_custom_kernels=True # native Torch operator path, no JIT/compiler or build.
    tok=AutoProcessor.from_pretrained(ART,local_files_only=True,use_fast=False)
    m,l=OmDetTurboForObjectDetection.from_pretrained(ART,config=cfg,local_files_only=True,use_safetensors=True,output_loading_info=True)
    need(not any(l.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),'weight lineage '+str(l))
    m=m.eval().to('cuda:0' if cuda else 'cpu')
    meta=dict(safetensors_sha=SHA,revision=REV,weights=461822656,torch=torch.__version__,vision=torchvision.__version__,transformers=transformers.__version__,
              classes=CLASSES,prompt=TASK,native_threshold=.30,native_nms=.50,vision_input=tok.image_processor.size,official_queries=cfg.num_queries,
              output_gates='official examples (threshold) and installed processor defaults (NMS)',
              compiled_custom_kernels=False,gpu=cuda)
    return m,tok,meta

def frame(m,processor,path,h,w,cuda):
    import torch,numpy as np
    from PIL import Image
    with Image.open(path) as image:
        need(image.size==(w,h),'registered RGB')
        x=processor(images=image.convert('RGB'),text=list(CLASSES),task=TASK,return_tensors='pt')
    if cuda:x=x.to('cuda:0')
    if cuda:torch.cuda.synchronize()
    t=time.monotonic()
    with torch.inference_mode():y=m(**x)
    need(y.decoder_coord_logits.shape==(1,900,4) and y.decoder_class_logits.shape==(1,900,12) and y.encoder_coord_logits.shape==(1,900,4),'true official route shapes')
    need(all(torch.isfinite(z).all().item() for z in (y.decoder_coord_logits,y.decoder_class_logits,y.encoder_coord_logits)),'finite native tensors')
    with torch.inference_mode():d=processor.post_process_grounded_object_detection(y,text_labels=list(CLASSES),threshold=.30,nms_threshold=.50,target_sizes=[(h,w)])[0]
    b=d['boxes'].float().cpu().numpy();c=d['labels'].long().cpu().numpy();s=d['scores'].float().cpu().numpy()
    if 'text_labels' in d:
        need(d['text_labels']==[CLASSES[int(k)] for k in c], 'processor class semantic order mismatch')
    need(np.isfinite(b).all() and ((c>=0)&(c<12)).all() and ((s>=0)&(s<=1)).all(),'native class mapping')
    rows=[]
    for box,k,score in zip(b,c,s):
        x0,y0,x1,y1=np.clip(box/np.asarray([w,h,w,h]),0,1)
        if x1>x0 and y1>y0:rows.append([int(k),float((x0+x1)/2),float((y0+y1)/2),float(x1-x0),float(y1-y0),float(score),int(k)])
    pri=y.encoder_coord_logits[0].float().cpu().numpy()
    pri=np.clip(np.column_stack((pri[:,:2]-pri[:,2:]/2,pri[:,:2]+pri[:,2:]/2)),0,1)
    pri=pri[(pri[:,2]>pri[:,0])&(pri[:,3]>pri[:,1])].tolist()
    return rows,pri,time.monotonic()-t

def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=4,choices=(4,32));p.add_argument('--output',default='cpu-real4')
    p.add_argument('--reload-prefix');p.add_argument('--reuse-prefix')
    a=p.parse_args()
    need(Path(sys.executable)==PY and os.getenv('CUDA_VISIBLE_DEVICES')=='','canonical CPU-only')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m,pr,meta=model(False);print(json.dumps(meta,allow_nan=False),flush=True)
    if a.reload_prefix:
        earlier=json.loads((D/(a.reload_prefix+'.private.json')).read_bytes())
        im=frames(4)[0]; name=im['file_name']
        rows,pre,s=frame(m,pr,ROOT/'datasets/Train2000/visible'/name,im['height'],im['width'],False)
        need(len(rows)>0 and rows==earlier[Path(name).stem], 'independent loaded official rows diverged')
        need(not torch.cuda.is_initialized(), 'CPU-only independent load')
        emit(D/(a.output+'-aggregate.json'),dict(meta,outcome='INDEPENDENT_EXACT_NATIVE_ROWS',rows=len(rows),proposals=len(pre),elapsed_s=s))
        return
    out={};props={};secs=[];count=Counter()
    if a.reuse_prefix:
        out=json.loads((D/(a.reuse_prefix+'.private.json')).read_bytes())
        props=json.loads((D/(a.reuse_prefix+'-center-proposals.private.json')).read_bytes())
        expect={Path(v['file_name']).stem for v in frames(4)}
        need(set(out)==set(props)==expect and a.n==32,'reuse exact frozen CPU first-four only')
        count.update(str(r[0]) for rows in out.values() for r in rows)
    for im in frames(a.n):
        name=im['file_name']
        if Path(name).stem in out:continue
        rows,pre,s=frame(m,pr,ROOT/'datasets/Train2000/visible'/name,im['height'],im['width'],False)
        out[Path(name).stem]=rows;props[Path(name).stem]=pre;secs.append(s);count.update(str(r[0]) for r in rows)
        print(json.dumps(dict(frame=len(out),classes=len(rows),native_query_boxes=len(pre),wall_s=s)),flush=True)
    need(not torch.cuda.is_initialized(),'no CUDA')
    emit(D/(a.output+'.private.json'),out);emit(D/(a.output+'-center-proposals.private.json'),props)
    emit(D/(a.output+'-aggregate.json'),dict(meta,frames=len(out),row_by_class=dict(count),median_native_pre_decoder_queries=statistics.median(map(len,props.values())),
       median_s=statistics.median(secs),total_forward_wall_s=sum(secs),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
       uses_existing_bank_or_gt_for_candidate_selection=False))
if __name__=='__main__':main()
