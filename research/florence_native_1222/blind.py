"""Frozen zero-training Florence-2 detector; authoritative model/processor hashes, local-only CPU."""
from pathlib import Path
import sys,json,hashlib,os,gzip,math,time,resource,re
ROOT=Path.home()/'projects/mmd'; D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-florence-native-1222';M=D/'model'
A=(('person','man','woman','child','boy','girl','pedestrian','people'),('boat','ship','sailboat','speedboat','canoe','kayak'),('animal','bird','dog','cat','horse','cow','sheep','goat','elephant','bear','zebra','giraffe','deer','duck','rabbit','pigeon','chicken','monkey','pig'),('bench','chair','seat','stool','armchair'),('sign','traffic sign','stop sign','road sign','street sign','signboard'),('bicycle','bike'),('car','sedan','suv','taxi','sports car'),('ball','sports ball','soccer ball','basketball','tennis ball','baseball','volleyball'),('lamp','street lamp','streetlight','street light','lamppost','light fixture'),('trash can','garbage can','trash bin','garbage bin','waste bin'),('drone','quadcopter','uav'),('tricycle',))
MAP={s:j for j,c in enumerate(A) for s in c}
def hashf(p):
 z=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):z.update(b)
 return z.hexdigest()
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def emit(p,d):
 if p.exists():assert read(p)==d;return
 b=json.dumps(d,separators=(',',':'),allow_nan=False).encode('utf8')
 q=p.with_name('.'+p.name+'.'+str(os.getpid()))
 with q.open('xb') as f:f.write(gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b);f.flush();os.fsync(f.fileno())
 q.rename(p)
def roster(k):
 m=read(D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json');assert 'annotations' not in m and len(m['images'])==700
 out=[]; seen=set()
 for im in sorted(m['images'],key=lambda a:hashlib.sha256(('detic-fixed-b700-scene-v1:'+a['file_name']).encode()).digest()):
  s=Path(im['file_name']).stem;grp=str(m['scenes'][s]);
  if grp not in seen:out.append(im);seen.add(grp)
  if len(out)==k:return out
 raise ValueError('unique scene roster')
def main():
 assert Path.cwd()==ROOT and Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python' and os.getenv('CUDA_VISIBLE_DEVICES')==''
 assert os.getenv('HF_HUB_OFFLINE')=='1' and os.getenv('TRANSFORMERS_OFFLINE')=='1'
 h=read(D/'pins.json');assert all(hashf(M/n)==v for n,v in h['model'].items()) and h['model']['model.safetensors']=='03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060'
 import torch,transformers
 from PIL import Image
 import numpy as np
 from transformers import CLIPImageProcessor,BartTokenizerFast
 from model.configuration_florence2 import Florence2Config
 from model.modeling_florence2 import Florence2ForConditionalGeneration
 from model.processing_florence2 import Florence2Processor
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(46);assert transformers.__version__=='4.44.2'
 tok=BartTokenizerFast.from_pretrained(str(M),local_files_only=True)
 pr=Florence2Processor(CLIPImageProcessor.from_pretrained(str(M),local_files_only=True),tok)
 con=Florence2Config.from_pretrained(str(M),local_files_only=True)
 model,info=Florence2ForConditionalGeneration.from_pretrained(str(M),config=con,local_files_only=True,use_safetensors=True,attn_implementation='eager',output_loading_info=True)
 assert not any(info[k] for k in ('error_msgs','missing_keys','unexpected_keys','mismatched_keys')),info
 model.eval();size=int(sys.argv[1]) if len(sys.argv)>1 else 32;assert size in (4,32)
 time0=time.monotonic();ims=roster(size);pk=D/'progress';pk.mkdir(exist_ok=True);loc={tok.convert_tokens_to_ids('<loc_%d>'%j):j for j in range(1000)};assert len(loc)==1000
 shards={};flags=0
 for i,im in enumerate(ims):
  p=pk/(str(im['id'])+'.json.gz')
  if not p.exists():
   t=time.monotonic()
   with Image.open(ROOT/'datasets/Train2000/visible'/im['file_name']) as a:rgb=a.convert('RGB')
   w,hgt=rgb.size;assert (w,hgt)==(im['width'],im['height']);inp=pr(text='<OD>',images=rgb,return_tensors='pt')
   assert inp['pixel_values'].shape==(1,3,768,768)
   with torch.inference_mode():out=model.generate(input_ids=inp.input_ids,pixel_values=inp.pixel_values,do_sample=False,num_beams=3,max_new_tokens=1024,output_scores=True,return_dict_in_generate=True)
   seq=out.sequences[0];log=model.language_model.compute_transition_scores(out.sequences,out.scores,out.beam_indices,normalize_logits=True)[0]
   assert len(seq)-1==len(log);res=pr.post_process_generation(sequence=seq,transition_beam_score=log,task='<OD>',image_size=(w,hgt))['<OD>']
   bb=res['bboxes'];lb=res['labels'];sc=res.get('scores',[]);assert len(bb)==len(lb)==len(sc)
   ids=seq.tolist();logs=log.tolist();cand=[];i0=1
   while i0+3<len(ids):
    if all(v in loc for v in ids[i0:i0+4]):
     q=[loc[v] for v in ids[i0:i0+4]];b=[(u+.5)/1000*v for u,v in zip(q,(w,hgt,w,hgt))];ss=math.exp(sum(logs[i0-1:i0+3])/4);cand.append([b,ss,i0]);i0+=4
    else:i0+=1
   # Sequence may contain syntactically valid locations without a preceding class. Demand coordinate/score identity for every emitted box.
   used=set()
   for b,ss in zip(bb,sc):
    match=next((j for j,(g,a,_) in enumerate(cand) if j not in used and max(abs(x-y) for x,y in zip(b,g))<.001 and abs(a-ss)<1e-5),None)
    assert match is not None,('coordinate/token alignment',b,ss,cand[:8]);used.add(match)
   rows=[];bad=0;unmapped={}
   for b,label,score in zip(bb,lb,sc):
    key=' '.join(label.lower().strip().split()); assert all(math.isfinite(z) for z in [*b,score])
    if key not in MAP:unmapped[key]=unmapped.get(key,0)+1;continue
    x,y,X,Y=(max(0,min(v,z)) for v,z in zip((w,hgt,w,hgt),b))
    if X<=x or Y<=y:bad+=1;continue
    rows.append([MAP[key],(x+X)/2/w,(y+Y)/2/hgt,(X-x)/w,(Y-y)/hgt,score])
   srows=[[q[0],1-q[1],*q[2:]] for q in rows]
   emit(p,dict(T=rows,S=srows,decoded=res,unmapped=unmapped,degenerate=bad,verified_native_boxes=len(bb),tokens=ids,transition_score=logs,decoded_boxes_no_class=len(cand)-len(used),sec=time.monotonic()-t))
  v=read(p);assert len(v['tokens'])==len(v['transition_score'])+1 and len(v['T'])==len(v['S']);shards[str(im['id'])]=hashf(p);flags+=len(v['T'])
  print(i+1,size,len(v['T']),len(v['tokens']),v['sec'],flush=True)
 emit(D/('before-labels-%d.json'%size),dict(B=size,B_labels_read=False,method='official OD; avg_loc_scores; native beam3; no visual cropping or old proposals',model_sha=h['model']['model.safetensors'],vendor_sha=hashf(D/'pins.json'),code_sha=hashf(Path(__file__)),transformers=transformers.__version__,B_shards=shards,model_keys=len(model.state_dict()),actual_rows=flags,wall_s=time.monotonic()-time0,cpu_s=time.process_time(),rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':main()
