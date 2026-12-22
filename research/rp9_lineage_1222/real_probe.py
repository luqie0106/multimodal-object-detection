"""Independent frozen-model reload and real B700 inference identity screen; GPU never enabled."""
import sys,os,json,gzip,hashlib,time
from pathlib import Path
import torch,numpy as np
H=Path.home();ROOT=H/'projects/mmd';P=H/'.local/share/mmd-q-ssd-20261221/dot-rp9-lineage-1222';SRC=ROOT/'runs/research/rp9-b700-20261217a-recovery'
assert Path.cwd()==ROOT and Path(sys.executable)==H/'miniconda3/envs/fusion/bin/python' and os.environ['CUDA_VISIBLE_DEVICES']==''
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inferred_model(device='cpu'):
 assert sha(SRC/'rp9.py')=='1ed38aeb3a838e72553c0bea6a9f9d24a28e5738c06fd17830fbb79408aa616c'
 sys.path.insert(0,str(SRC));import rp9 as RP
 assert sha(SRC/'adapt_cls.pth')=='e73c797c514f8e4088560d655e8e2d08b51df27140f5dff5b20b406232aa3744'
 sd=RP.inventory();model=RP.Model(sd,device,adapt=True);del sd
 weights=torch.load(SRC/'adapt_cls.pth',weights_only=True,map_location=device);res=model.learn.load_state_dict(weights,strict=True)
 assert not res.missing_keys and not res.unexpected_keys and all(torch.equal(model.learn[k].detach(),v) for k,v in weights.items());return RP,model.eval(),len(weights)
def main():
 torch.manual_seed(20261217);torch.set_num_threads(1);t=time.perf_counter();RP,m,slots=inferred_model();RP.cv2.setNumThreads(0);E=ROOT/'runs/research/astra-r7-guided-c2-paired-20261220a/source';sys.path[:0]=[str(E),str(ROOT)];import e05_competition_eval as eval
 manifest=json.loads((P.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes());idx={Path(i['file_name']).stem:i for i in manifest['images']}
 # Same first four B700 images as archived, independent of GT, original order. Do not overwrite native GPU bank.
 out=[];proc=time.perf_counter();dr=RP.dcn_reference('cpu')
 with gzip.open(SRC/'native.jsonl.gz','rt') as fi, torch.inference_mode():
  for j,line in enumerate(fi):
   if j==4:break
   stem,rows,keep=json.loads(line);meta=idx[stem];w=meta['width'];h=meta['height'];name=meta['file_name'];assert Path(name).name==name
   x,_,sh=RP.sample((stem,ROOT/'datasets/Train2000/visible'/name,w,h,[]));q=RP.export(m,x,sh);raw={v['query']:v for v in rows};prior=[raw[i] for i in keep]
   ov=[];scd=[];counts={}
   for a in prior:
    b=[v for v in q if v['cls']==a['cls']];best=max(b,key=lambda z:eval.iou(a['xyxy'],z['xyxy']),default=None)
    iou=0 if best is None else eval.iou(a['xyxy'],best['xyxy']);ov.append(iou)
    if best is not None:scd.append(abs(a['score']-best['score']))
   for th in (.5,.75,.9,.95):counts[str(th)]=sum(v>=th for v in ov)
   assert prior and q
   print('probe',stem, len(prior),len(q),min(ov),counts,max(scd,default=0),flush=True)
   out.append(dict(stem=stem,archive_rows=len(prior),current_rows=len(q),matched_same_class=counts,min_best_iou=min(ov),max_best_score_delta=max(scd),input_shape=list(x.shape)))
 outj=dict(outcome='MEASURED_CURRENT_CPU_VS_ARCHIVED_GPU',weight_sha=sha(SRC/'rp9.pth'),class_head_sha=sha(SRC/'adapt_cls.pth'),implementation=sha(SRC/'rp9.py'),class_names=list(RP.NAMES),learned_tensors=slots,real_cpu_seconds=time.perf_counter()-proc,wall_s=time.perf_counter()-t,dcn_cpu_reference_abs=dr,rows=out,scope='Only includes four selected frames, CPU vs archived GPU tolerance not bit parity; no AP or GPU proof')
 with (P/'probe.json').open('x') as f:json.dump(outj,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
