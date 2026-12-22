"""Frozen matched 640 single RGB view zero-training O365v1 / COCO YOLO26m native prediction. Never scans labels."""
import os,sys,time,hashlib,json,resource,gzip
from pathlib import Path
P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-objects365-native-1222'
R=Path.home()/'projects/mmd'; sys.path.insert(0,str(R))
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and R==Path.cwd()
import torch,cv2
torch.set_num_threads(1);cv2.setNumThreads(0)
from ultralytics import YOLO
COCO=R/'runs/research/astra-round7-yolo26-ml-p2-paired-smoke-20261220a/donors/yolo26m.pt'
FILES={'O':(P/'weights/yolo26m-objv1-150.pt','e16bb4be917b36071d2b6bccb348887db0f3141fc837a3ee945256100fad9065'),'C':(COCO,'401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7')}
# Subset mapping, not exhaustively equating every possible class. E.g. no UAV/plane, rickshaw/tricycle, traffic light/street lamp.
ALIASES=[['person'],['boat','sailboat','ship'],['wild bird','bird','horse','cat','dog','cow','sheep','bear','elephant','giraffe','zebra','pigeon','duck','goose','deer','chicken','swan','rabbit','eagle','monkey','pig','camel','antelope','parrot'],['bench','chair','stool'],['stop sign','traffic sign','crosswalk sign'],['bicycle'],['car','sports car','suv'],['sports ball','soccer','baseball','american football','basketball','tennis ball','golf ball','volleyball'],['lamp','street lights'],['trash bin/can'],[],['tricycle']]
CLASS={k:n for n,items in enumerate(ALIASES) for k in items}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    b=json.dumps(v,separators=(',',':'),allow_nan=False).encode();q=p.with_name(p.name+'.partial')
    with q.open('wb') as f:f.write(gzip.compress(b,mtime=0) if p.suffix=='.gz' else b);f.flush();os.fsync(f.fileno())
    assert not p.exists();q.replace(p)
def main():
    m=json.loads((P.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes())
    assert set(m)=={'images','scenes'} or 'annotations' not in m
    images=sorted(m['images'],key=lambda a:int(a['id']))
    assert len(images)==700 and len({v['file_name'] for v in images})==700
    models={}; maps={}
    for a,(p,d) in FILES.items():
        assert sha(p)==d
        models[a]=YOLO(p);maps[a]={int(k):CLASS[s] for k,s in models[a].names.items() if s in CLASS}
    assert len(models['O'].names)==365 and len(models['C'].names)==80
    bank=P/'shards';bank.mkdir(exist_ok=True)
    t=time.monotonic();chunks={}
    for i in range(0,700,10):
        rows=images[i:i+10];f=bank/f'{i:04}.json.gz'
        if f.exists(): 
            v=json.loads(gzip.decompress(f.read_bytes()));assert set(v)=={'O','C'} and all(set(y)=={a['file_name'] for a in rows} for y in v.values())
        else:
            v={k:{} for k in models}
            for j in range(0,len(rows),2):
                g=rows[j:j+2];pixels=[cv2.imread(str(R/'datasets/Train2000/visible'/h['file_name'])) for h in g];assert all(im is not None and tuple(im.shape[:2])==(h['height'],h['width']) for im,h in zip(pixels,g))
                for a,model in models.items():
                    out=model.predict(pixels,device='cpu',imgsz=640,conf=.001,max_det=300,batch=2,half=False,rect=False,verbose=False,save=False)
                    for z,h in zip(out,g):
                        raw=z.boxes.xywhn.cpu().tolist();cl=z.boxes.cls.cpu().tolist();sc=z.boxes.conf.cpu().tolist()
                        v[a][h['file_name']]=[[maps[a][int(c)],*b,float(s),int(c)] for c,b,s in zip(cl,raw,sc) if int(c) in maps[a] and min(b[2:])>0]
            write(f,v)
        chunks[f.name]=sha(f)
        if i%50==0:print(i+10,'/700',time.monotonic()-t,flush=True)
    write(P/'before-labels.json',{'shards':chunks,'images':700,'models':{k:h for k,(p,h) in FILES.items()},'mapping':maps,'cpu_s':time.process_time(),'wall_s':time.monotonic()-t,'rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'labels_read':False,'gpu':False})
if __name__=='__main__':main()
