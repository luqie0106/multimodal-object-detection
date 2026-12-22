import json,gzip,numpy as np,os,sys,hashlib,time,resource
from pathlib import Path
import torch,cv2
from PIL import Image
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation,SegformerImageProcessor
R=Path.home()/'projects/mmd';P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-ade-native-1222'
assert Path.cwd()==R and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1';torch.set_num_threads(1);cv2.setNumThreads(0)
MAPPED=[['person'],['boat','ship'],['animal'],['chair','armchair','seat','bench','swivel chair','stool'],['signboard'],['bicycle'],['car'],['ball'],['light','streetlight','lamp','chandelier','sconce'],['ashcan'],[],[]]; MAP={x:k for k,v in enumerate(MAPPED) for x in v}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wr(p,v):
    b=json.dumps(v,allow_nan=False,separators=(',',':')).encode();q=p.with_suffix('.part');q.write_bytes(gzip.compress(b,mtime=0) if p.suffix=='.gz' else b);q.replace(p)
def main():
    t=time.monotonic();h='187ca07bea003a5717c63d04ea90b07f33cd033c0ebf44b4b89fce5070d6c8f3';model=P/'model'
    assert sha(model/'pytorch_model.bin')==h
    proc=SegformerImageProcessor.from_pretrained(model,local_files_only=True)
    net,info=SegformerForSemanticSegmentation.from_pretrained(model,local_files_only=True,use_safetensors=False,output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),info
    net.eval();maps={int(k):MAP[s] for k,s in net.config.id2label.items() if s in MAP};assert len(net.config.id2label)==150
    ro=json.loads((P.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes());sg=ro['scenes'];m={}
    for im in sorted(ro['images'],key=lambda z:hashlib.sha256(('46|'+z['file_name']).encode()).digest()):m.setdefault(str(sg[Path(im['file_name']).stem]),im)
    ims=list(m.values())[:96];bd=P/'B';bd.mkdir(exist_ok=True);sums={}
    with torch.inference_mode():
        for j,im in enumerate(ims):
            f=bd/(str(im['id'])+'.json.gz')
            if not f.exists():
                with Image.open(R/'datasets/Train2000/visible'/im['file_name']) as z:
                    assert z.size==(im['width'],im['height']); x=proc(images=z.convert('RGB'),return_tensors='pt').pixel_values
                assert x.shape==(1,3,512,512)
                logits=net(pixel_values=x).logits; p,cl=F.interpolate(logits,size=(512,512),mode='bilinear',align_corners=False)[0].softmax(0).max(0);p,cl=p.numpy(),cl.numpy()
                rows=[]
                for cat in set(np.unique(cl).tolist())&set(maps):
                    n,ids,st,_=cv2.connectedComponentsWithStats((cl==cat).astype(np.uint8),8,cv2.CV_32S);weight=np.bincount(ids.ravel(),weights=p.ravel(),minlength=n)
                    for i,(x,y,w,hh,sz) in enumerate(st[1:].tolist(),1):
                        rows.append([maps[cat],(x+w/2)/512,(y+hh/2)/512,w/512,hh/512,float(weight[i]/sz)])
                rows=sorted(rows,key=lambda r:(-r[-1],*r[:5]))[:300]
                geom=sorted(rows,key=lambda r:(r[1],r[2],r[3],r[4],r[0],r[-1])); sh=geom[len(geom)//2:]+geom[:len(geom)//2]
                srows=[[q[0],*r[1:5],q[-1]] for r,q in zip(geom,sh)]
                wr(f,{'T':rows,'S':srows})
            sums[str(im['id'])]=sha(f)
            if (j+1)%20==0:print(j+1,'/96',flush=True)
    wr(P/'before-labels.json',dict(weight_sha=h,model='nvidia/segformer-b2-finetuned-ade-512-512',B=96,B_labels_read=False,b_shards=sums,mapping=maps,wall_s=time.monotonic()-t,cpu_s=time.process_time(),rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':main()
