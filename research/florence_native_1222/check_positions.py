"""Second-process coordinate and native location confidence validation, without importing Torch, Transformers or model."""
import json,math,sys,re
from blind import D,M,hashf,read,emit
n=int(sys.argv[1]);s=read(D/f'before-labels-{n}.json')
safe=read(D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json')
sz={str(v['id']):(v['width'],v['height']) for v in safe['images']}
tk=read(M/'tokenizer.json');assert len(tk['model']['vocab'])==50265 and len(tk['added_tokens'])==5 and {v['content'] for v in tk['added_tokens']}=={'<s>','</s>','<pad>','<unk>','<mask>'}
assert hashf(M/'processing_florence2.py')==read(D/'pins.json')['model']['processing_florence2.py']
# The pinned processor adds od-/ocr-open/close first, then loc_0..999 in numeric order.
offset=len(tk['model']['vocab'])+4;total=malformed=0;de=ds=0.
for k,h in s['B_shards'].items():
 f=D/'progress'/(k+'.json.gz');assert hashf(f)==h;z=read(f);ww,hh=sz[k];bs=z['decoded']['bboxes'];ss=z['decoded'].get('scores',[]);unused=set(range(len(bs)))
 t=z['tokens'];p=z['transition_score'];i=1;assert len(p)+1==len(t)
 while i+3<len(t):
  grp=t[i:i+4]
  if not all(offset<=x<offset+1000 for x in grp):i+=1;continue
  px=[(v-offset+.5)*d/1000 for v,d in zip(grp,(ww,hh,ww,hh))];ps=math.exp(sum(p[i-1:i+3])*.25)
  match=[j for j in sorted(unused) if max(abs(a-b) for a,b in zip(px,bs[j]))<.001 and abs(ps-ss[j])<1e-5]
  if match:
   j=match[0];unused.remove(j);de=max(de,max(abs(a-b) for a,b in zip(px,bs[j])));ds=max(ds,abs(ps-ss[j]));total+=1
  else:malformed+=1
  i+=4
 assert not unused
emit(D/f'position-readback-{n}.json',{'separate_process_no_model_or_tokenizer':True,'images':n,'boxes_checked':total,'unpaired_four_token_groups':malformed,'coordinate_max_abs_error_original_px':de,'score_max_abs_error':ds,'blind_sha256':hashf(D/f'before-labels-{n}.json')})
