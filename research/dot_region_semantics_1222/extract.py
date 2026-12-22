"""CPU-only scene-held, frozen OWLv2 tokens and ECDet encoder readout, Train1400 only."""
import os,sys,json,time,hashlib,resource,binascii
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as V
R=Path.home()/'projects/mmd'
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-region-semantics-1222'
OWL=R/'runs/research/owlv2-b700-20261217a'
EC=R/'runs/research/ecdet_x_migration_20261209'
ANN=R/'runs/data/mmd-r11-coco/train.json'
SC=R/'runs/val/mmd-r4a-scene-reviewed.json'
SRC=EC/'source-guarded-04/ecdetseg'
ECW=EC/'formal-final-20261209a/final.pth'
CFG=EC/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for z in iter(lambda:f.read(1<<20),b''):h.update(z)
    return h.hexdigest()
def h(*k):return hashlib.sha256('|'.join(map(str,(46,*k))).encode()).hexdigest()
def dump(p,o):
    b=json.dumps(o,allow_nan=False,indent=1).encode()
    if p.exists():
        assert p.read_bytes()==b;return
    q=p.with_suffix('.tmp-'+str(os.getpid()))
    with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    assert q.read_bytes()==b
    os.replace(q,p)
def inter(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def best(box,c,rows,anyclass=False):
    a=inter(box,box)
    return max((t/(a+inter(b,b)-t) for b,k in rows if (k==c or anyclass) and (t:=inter(box,b))>0),default=0.)
def delta(b,others,w,h0):
    # Same-size box sampled on predeclared 8x8 translation grid. Min overlapping GT area,
    # ties resolved by smallest translation; no class/teacher/student consulted.
    bw,bh=b[2]-b[0],b[3]-b[1]
    candidates=[]
    for x in np.linspace(0,w-bw,8):
        for y in np.linspace(0,h0-bh,8):
            r=[x,y,x+bw,y+bh]
            if inter(b,r)>1e-5:continue
            candidates.append((sum(inter(r,u) for u in others),((x-b[0])/w)**2+((y-b[1])/h0)**2,r))
    if not candidates:return None
    e,_,r=min(candidates,key=lambda z:z[:2])
    return r if e<1e-5 else None
def region(a,box,ex,frame,fgonly=False):
    # Exact area-of-overlap quadrature inside spatial cells. No centre-cell exclusion for tiny regions.
    H,W,C=a.shape; sx,sy=frame[0]/W,frame[1]/H
    def weights(b):
        xx=np.arange(W)*sx;yy=np.arange(H)*sy
        return np.outer(np.maximum(0,np.minimum(yy+sy,b[3])-np.maximum(yy,b[1])),
                        np.maximum(0,np.minimum(xx+sx,b[2])-np.maximum(xx,b[0])))
    x,y,X,Y=box; w0,h0=X-x,Y-y
    fore=weights(box)
    ext=[max(0,x-.25*w0),max(0,y-.25*h0),min(ex[0],X+.25*w0),min(ex[1],Y+.25*h0)]
    ring=np.maximum(0,weights(ext)-fore)
    for other in ex[2]:
        if other is box:continue
        # Conservatively exclude an entire ring cell touching an annotated object.
        ring[weights(other)>1e-8]=0
    def avg(w):
        ok=w>0
        if not ok.any():return np.zeros(C,np.float32)
        return (a[ok]*(w[ok,None]/w[ok].sum()).astype(np.float32)).sum(0)
    v=avg(fore); b=avg(ring)
    return v,b,ring.sum()>0
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','2')));torch.set_num_interop_threads(1)
    sys.path[:0]=list(map(str,[OWL,SRC,EC/'formal-scripts-07',R/'runs/ops/deps-transformers-4.55.4-20261217/py']))
    import common as oc
    from owlv2_mmd import load,predict_raw,decode
    from engine.core import YAMLConfig
    from ecdet_adapter import native_to_rows,nms_top100
    assert digest(ANN)=='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
    assert digest(SC)=='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
    assert digest(ECW)=='3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b'
    z=json.loads(ANN.read_text());g=json.loads(SC.read_text())['scene_groups']
    ims=defaultdict(list);ann=defaultdict(list)
    for im in z['images']:
        assert Path(im['file_name']).name==im['file_name'];ims[str(g[Path(im['file_name']).stem])].append(im)
    for an in z['annotations']:
        if not an.get('iscrowd',0):ann[an['image_id']].append(an)
    assert len(z['images'])==1400
    ids=sorted(ims,key=lambda s:h('scene',s))[:96]
    plan=[(s,sorted(ims[s],key=lambda i:h('frame',i['file_name']))[0]) for s in ids]
    dump(D/'plan.json',{'seed':46,'images':plan,'ANN':digest(ANN),'SC':digest(SC),'ECW':digest(ECW),'OWLW':oc.WEIGHT})
    m,p=load(OWL/'weights',torch.device('cpu'));ec_cfg=YAMLConfig(str(CFG));ec=ec_cfg.model.eval().requires_grad_(False)
    weights=torch.load(ECW,map_location='cpu',mmap=True,weights_only=True)
    assert (weights['last_epoch'],weights['ema']['updates'])==(49,35000)
    ec.load_state_dict(weights['ema']['module'],strict=True);del weights;pp=ec_cfg.postprocessor.eval()
    t0=time.monotonic()
    for idx,(sc,im) in enumerate(plan):
        f=D/'rows'/('%03d.npz'%idx)
        seal=f.with_suffix('.sha256')
        if f.exists() and seal.exists():
            assert seal.read_text().strip()==digest(f);continue
        if f.exists():raise RuntimeError('unsealed partial row: '+str(f))
        image=Image.open(R/'datasets/Train2000/visible'/im['file_name']).convert('RGB')
        w,hg=image.size;assert (w,hg)==(im['width'],im['height'])
        boxes=[];labels=[];aids=[]
        for a in ann[im['id']]:
            x,y,ww,hh=a['bbox'];b=[max(0,x),max(0,y),min(w,x+ww),min(hg,y+hh)]
            if inter(b,b)>0:boxes.append(b);labels.append(a['category_id']);aids.append(a['id'])
        with torch.inference_mode():
            t=predict_raw(m,p,image)
            a=t.image_embeds[0].float().contiguous().numpy()
            assert a.shape==(60,60,768)
            _,rows=decode(t,image.size); tr=[(u['xyxy'],u['cls']) for u in rows];del t
            xx=V.normalize(V.to_tensor(V.resize(image,[1024,1024])),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0)
            maps=ec.forward_features(xx)
            assert maps[0].shape[-2:]==(128,128) and maps[1].shape[-2:]==(64,64)
            o=ec.decoder(maps);nat=pp(o,torch.tensor([[w,hg]],dtype=torch.float32))[0]
            rr=nms_top100([v for v in native_to_rows(nat,w,hg) if v[5]>=.001],torch)
            sr=[([(cx-bw/2)*w,(cy-bh/2)*hg,(cx+bw/2)*w,(cy+bh/2)*hg],int(c)) for c,cx,cy,bw,bh,_ in rr]
            mm=[v[0].permute(1,2,0).float().contiguous().numpy() for v in maps[:2]]
        d=defaultdict(list)
        for j,(b,c,aid) in enumerate(zip(boxes,labels,aids)):
            shift=delta(b,boxes,w,hg)
            ef=[];ev=[]
            ex=(w,hg,boxes)
            for v in mm:
                ff,bb,ok=region(v,b,ex,(w,hg));ef.append(ff-bb);ev.append(ok)
            ff,bb,tok=region(a,b,ex,(max(w,hg),)*2)
            if shift is not None:
                shifted,_,_=region(a,shift,ex,(max(w,hg),)*2)
            else:shifted=np.zeros_like(ff)
            d['student'].append(np.concatenate(ef));d['teacher'].append(ff-bb)
            d['fg'].append(ff);d['bg'].append(bb);d['shift'].append(shifted)
            d['semantic_ok'].append(tok and all(ev));d['has_shift'].append(shift is not None)
            d['category'].append(c);d['aid'].append(aid)
            d['area'].append(inter(b,b)/(w*hg));d['subtoken'].append(inter(b,b)/(max(w,hg)/60)**2<1)
            for name,rows in [('t',tr),('s',sr)]:
                d[name+'iou'].append(best(b,c,rows));d[name+'any'].append(best(b,c,rows,True))
        d.update(scene=sc,stem=Path(im['file_name']).stem,boxes=np.array(boxes).reshape(-1,4),
                 owl_rows=len(tr),student_rows=len(sr),n=len(boxes))
        q=f.with_suffix('.tmp')
        with q.open('wb') as h1:np.savez_compressed(h1,**d);h1.flush();os.fsync(h1.fileno())
        with np.load(q,allow_pickle=False) as restored:assert restored['n']==len(boxes) and restored['scene']==sc and (len(boxes)==0 or np.isfinite(restored['teacher']).all())
        os.replace(q,f);seal.write_text(digest(f)+'\n')
        print(json.dumps(dict(i=idx+1,gt=len(boxes),elapsed=time.monotonic()-t0,rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),flush=True)
if __name__=='__main__':main()
