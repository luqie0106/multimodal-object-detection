import json,hashlib,os,sys,time,resource,gzip
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image
from transformers import Mask2FormerForUniversalSegmentation,Mask2FormerImageProcessor
from fetch import sources,sha,P as D
R=Path.home()/'projects/mmd'; torch.set_num_threads(1);torch.set_num_interop_threads(1)
M={'Bird':2,'Ground Animal':2,'Person':0,'Bench':3,'Street Light':8,'Traffic Sign (Front)':4,'Traffic Sign (Back)':4,'Trash Can':9,'Bicycle':5,'Boat':1,'Car':6}
C={'person':0,'bicycle':5,'car':6,'boat':1,'bench':3,'chair':3,'stop sign':4,'sports ball':7}|dict.fromkeys('bird cat dog horse sheep cow elephant bear zebra giraffe'.split(),2)
def pack(p,x):
 b=json.dumps(x,allow_nan=False,separators=(',',':')).encode()
 t=p.with_suffix('.partial');b=gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b
 with t.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 assert not p.exists();t.replace(p)
def main(k):
 assert k in sources and R==Path.cwd() and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1';t0=time.monotonic()
 d=D/'model'/k;dm=D/'B'/k;dm.mkdir(exist_ok=True,parents=True);repo,rev,fn,n,h=sources[k]
 assert (d/fn).stat().st_size==n and sha(d/fn)==h
 net,info=Mask2FormerForUniversalSegmentation.from_pretrained(d,local_files_only=True,output_loading_info=True,weights_only=True,use_safetensors=(k=='M'));assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),info;net.eval()
 proc=Mask2FormerImageProcessor.from_pretrained(d,local_files_only=True);assert proc.size=={'height':384,'width':384}
 names={int(i):v for i,v in net.config.id2label.items()};mp=M if k=='M' else C;assert all(t in names.values() for t in mp),(set(mp)-set(names.values()));mp={i:mp[x] for i,x in names.items() if x in mp}
 ro=json.loads((D.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes());sg=ro['scenes'];v={}
 for im in sorted(ro['images'],key=lambda z:hashlib.sha256(('46|'+z['file_name']).encode()).digest()):v.setdefault(str(sg[Path(im['file_name']).stem]),im)
 imgs=list(v.values())[:96];bank={}
 with torch.inference_mode():
  for i,im in enumerate(imgs):
   s=Path(im['file_name']).stem;p=dm/(s+'.json.gz')
   if not p.exists():
    with Image.open(R/'datasets/Train2000/visible'/im['file_name']) as f:
     assert f.size==(im['width'],im['height']);x=proc(images=f.convert('RGB'),return_tensors='pt');w,hgt=f.size
    assert x.pixel_values.shape==(1,3,384,384);out=net(**x);log=out.class_queries_logits[0];msk=out.masks_queries_logits[0]
    assert log.shape==(200,len(names)+1) and msk.shape[0]==200 and torch.isfinite(log).all() and torch.isfinite(msk).all()
    sc,cls=log.softmax(-1).max(-1);rows=[];audit=[]
    for j in range(200):
     cid=int(cls[j])
     if cid not in mp:continue
     field=F.interpolate(msk[j:j+1,None],size=(hgt,w),mode='bilinear',align_corners=False)[0,0];supp=field>0
     if not supp.any():continue
     xx=supp.any(0).nonzero().flatten();yy=supp.any(1).nonzero().flatten();x0,x1=int(xx[0]),int(xx[-1])+1;y0,y1=int(yy[0]),int(yy[-1])+1;mult=float(torch.sigmoid(field[supp]).mean());prob=float(sc[j]);rows.append([mp[cid],(x0+x1)/(2*w),(y0+y1)/(2*hgt),(x1-x0)/w,(y1-y0)/hgt,prob*mult]);audit.append([j,cid,x0,y0,x1,y1,prob,mult,int(supp.sum())])
    pack(p,{'stem':s,'size':[w,hgt],'rows':rows,'audit':audit,'inferred_queries':200})
   bank[s]=sha(p)
   if (i+1)%16==0:print(k,i+1,flush=True)
 pack(D/('before-'+k+'.json'),{'B_labels_read':False,'shards':bank,'n':96,'model_sha256':sources[k][-1],'mapping':mp,'classes':{i:names[i] for i in mp},'wall':time.monotonic()-t0,'cpu':time.process_time(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
if __name__=='__main__':main(sys.argv[1])
