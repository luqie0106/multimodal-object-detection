"""Actual five RGB views, ECDet-X E50 EMA stride-8 visual field, sealed OOF initial boxes.
Full GT used solely for target identity/loss/evaluation; each query and its sampled features
use the clipped predicted ROI and only image pixels inside the deterministically chosen window.
"""
import os,sys,json,hashlib,time,resource,io
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import roi_align
ROOT=Path.home()/'projects/mmd';NV=Path.home()/'.local/share/mmd-q-ssd-20261221'
OUT=NV/'truncation-1222/out';SH=OUT/'views';SH.mkdir(exist_ok=True)
SEALED=NV/'signed-edges-1222/out';assert Path.cwd()==ROOT and os.environ.get('CUDA_VISIBLE_DEVICES')==''
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,b):
    tmp=p.with_name('.'+p.name+'.tmp')
    with open(tmp,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def js(p,o):write(p,(json.dumps(o,sort_keys=True,allow_nan=False,indent=2)+'\n').encode())
def put(dest,**kw):
    f=io.BytesIO();np.savez_compressed(f,**kw);write(dest,f.getvalue())
def xy(b):return np.c_[b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2]
def win(w,h):
    W,H=int(np.ceil(w*.625)),int(np.ceil(h*.625))
    return [(0,0,w,h)]+[(x,y,x+W,y+H) for y in (0,h-H) for x in (0,w-W)]
def geom(t,b,v,w,h):
    lo=np.tile(v[:2],2);size=np.tile(v[2:]-v[:2],2)
    truth=(t-lo)/size;vis=np.clip(truth,0,1)
    prior=np.clip((b-lo)/size,0,1)
    cut=np.stack([truth[:,0]<-1e-9,truth[:,1]<-1e-9,truth[:,2]>1+1e-9,truth[:,3]>1+1e-9],axis=1)
    valid=((vis[:,2:]-vis[:,:2])*size[:2]*[w,h]>=1-1e-8).all(1)
    qok=((prior[:,2:]-prior[:,:2])*size[:2]*[w,h]>=1-1e-8).all(1)
    return truth,vis,prior,cut,valid,qok
def unit():
    b=np.array([[0,0,1,1],[.25,.25,.5,.5],[0,.1,.2,.2],[.4,.4,.7,.7],[.8,.8,.9,.9]])
    g,vis,p,m,v,q=geom(b,b,np.array([.2,.2,.75,.75]),100,100)
    assert m[0].all() and not m[1].any() and not v[2] and not m[3].any() and not v[4]
    _,_,_,m,_,_=geom(b,b,np.array([0,0,1,1]),100,100);assert not m.any()
    for j,vv in enumerate([[.35,.3,.6,.55],[.3,.35,.55,.6],[.1,.2,.5,.75],[.2,.1,.75,.5]]):
        axis=[0,1,2,3][j]
        _,_,_,m,v,_=geom(np.array([[.3,.3,.55,.55]]),np.array([[.3,.3,.55,.55]]),np.asarray(vv),100,100)
        assert m[0,axis] and v[0]
@torch.inference_mode()
def main():
    t=time.monotonic();pp=time.process_time();torch.set_num_threads(1);unit()
    doc=ROOT/'runs/data/mmd-r11-coco/train.json';assert sha(doc)=='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
    images={i['id']:i for i in json.loads(doc.read_text())['images']};assert len(images)==1400
    p=ROOT/'runs/research/ecdet_x_migration_20261209'; sys.path.insert(0,str(p/'source-guarded-04/ecdetseg'))
    from engine.core import YAMLConfig
    cfg=YAMLConfig(str(p/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'))
    model=cfg.model;pt=p/'formal-final-20261209a/final.pth';digest=sha(pt)
    assert digest=='3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b'
    d=torch.load(pt,map_location='cpu',weights_only=True,mmap=True)
    assert d['ema']['updates']==35000
    model.load_state_dict(d['ema']['module'],strict=True);stem=torch.nn.Sequential(*model.backbone.backbone.patch_embed.convs).eval().requires_grad_(False)
    del model,d,cfg
    rng=np.random.default_rng(46);proj=torch.tensor(np.linalg.qr(rng.normal(size=(192,8)))[0].astype('float32'))
    mf=json.loads((SEALED/'manifest.json').read_text());n=0;ma={};skipped=0
    for filename,expected in mf['shards'].items():
        z=SEALED/'shards'/filename;assert sha(z)==expected
        with np.load(z,allow_pickle=False) as r:
            if 'empty' in r:continue
            iid=int(r['im'][0]);im=images[iid];p=xy(r['p'][:,1:5]);gt=xy(r['gt'][:,1:]);cl=r['p'][:,0].astype(int);ids=r['ids'];sc=int(r['sc'][0])
        target=SH/filename
        if not target.exists():
            with Image.open(ROOT/'datasets/Train2000/visible'/im['file_name']) as f:img=f.convert('RGB')
            w,h=img.size;assert [w,h]==[im['width'],im['height']]
            rows=[]
            for k,ww in enumerate(win(w,h)):
                window=np.array(ww,dtype='float64')/[w,h,w,h]
                tru,vis,prior,cut,valid,qok=geom(gt,p,window,w,h);keep=np.flatnonzero(valid&qok);skipped+=int(sum(valid&~qok))
                if not len(keep):continue
                inp=np.asarray(img.crop(ww).resize((1024,1024),Image.Resampling.BILINEAR))
                x=torch.from_numpy(inp.copy()).permute(2,0,1).float()[None]/255
                x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
                feat=stem(x);assert list(feat.shape)==[1,192,128,128]
                # fixed 3x3 region (12.5% ring context), clipped to current view; no outside pixels.
                q=prior[keep];wh=q[:,2:]-q[:,:2];roi=np.c_[q[:,:2]-.125*wh,q[:,2:]+.125*wh].clip(0,1)
                ff=roi_align(feat,[torch.tensor(roi*128,dtype=torch.float32)],(3,3),1.,2,aligned=True).permute(0,2,3,1)@proj
                for j,row in enumerate(keep):
                    rows.append(dict(features=ff[j].flatten().numpy(),p=prior[row],gt=tru[row],vis=vis[row],cut=cut[row],window=window,view=k,key=ids[row],cls=cl[row],scene=sc,image=iid))
            assert rows
            put(target,**{k:np.stack([v[k] for v in rows]) for k in rows[0]})
        with np.load(target,allow_pickle=False) as zz:assert zz['features'].shape[1]==72 and np.isfinite(zz['features']).all()
        ma[target.name]=sha(target);n+=1
        if n%20==0:print('sealed',n,flush=True)
    js(OUT/'features.json',dict(sha=ma,donor=digest,src=sha(__file__),input_manifest=sha(SEALED/'manifest.json'),images_with_matched_gt=n,source_images=len(mf['shards']),new_extraction_skipped_rows=skipped,wall_s=time.monotonic()-t,cpu_s=time.process_time()-pp,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cuda_initialized=torch.cuda.is_initialized()))
if __name__=='__main__':main()
