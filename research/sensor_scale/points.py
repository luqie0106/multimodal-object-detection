"""Frozen point-to-size assay. Run from TX project root, output beside this file."""
import gzip, hashlib, json, os, resource, sys, time
from pathlib import Path
import cv2
import numpy as np

assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
DATA = Path('datasets/Train2000')
RUN = Path('runs/research')
E5 = RUN/'astra-mask-vanilla-extend-prep-20261221a/E5'
size = np.array([1024, 576])
sys.path.insert(0, str(Path.cwd()))
import e05_competition_eval as E


def split(tag, sha):
    b = Path('.e02-split/multimodal_' + tag + '.txt').read_bytes()
    assert hashlib.sha256(b).hexdigest() == sha
    return [Path(x.replace('\\', '/')) for x in b.decode('utf-8-sig').splitlines() if x.strip()]


train = split('train_70', '096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9')
val = split('val_30', 'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa')
assert len(train)==1400 and len(val)==600 and len({p.stem for p in train+val})==2000


def getbank():
    p = E5/'export/vanilla.json.gz'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == '5d80ed5c6881e31dc8e14fb6e882a64cf3d48904d450a6b2d381aede36736ffc'
    with gzip.open(p) as f:
        a = json.load(f)
    assert set(a)=={p.stem for p in val}
    return a


def labels(p):
    return E.read_labels(DATA/'labels'/(p.stem+'.txt'))[0]


def samples(p, rows):
    # No scale, score, image id, target count or GT box corners in features.
    xy = (np.floor(rows[:,1:3]*size/8)+.5)*8
    xy = np.clip(xy, 4, size-4)
    rgb, ir = [cv2.imread(str(DATA/m/p.name), cv2.IMREAD_GRAYSCALE) for m in ['visible','infrared']]
    d = cv2.imread(str(DATA/'depth'/p.name), cv2.IMREAD_UNCHANGED)
    assert rgb.shape==ir.shape==d.shape[:2]
    ok = (d.dtype==np.uint16 and d.ndim==2)
    assert ok or (d.dtype==np.uint8 and d.ndim==3)
    if not ok:
        d = np.zeros(rgb.shape, np.uint16)
    h,w = rgb.shape
    x,y = np.meshgrid(np.arange(-4,5),np.arange(-4,5))
    ret = {'P':[np.eye(12)[rows[:,0].astype(int)], xy/size, np.full((len(xy),1),ok)],
           'R':[], 'I':[], 'J':[], 'M':[], 'D':[], 'S':[]}
    for radius in [12,36,108]:
        u = np.floor((xy[:,0,None,None]+radius*x/4)*w/1024).astype(int).clip(0,w-1)
        v = np.floor((xy[:,1,None,None]+radius*y/4)*h/576).astype(int).clip(0,h-1)
        us = (u+w//2)%w
        for k,a in [('R',rgb[v,u]),('I',ir[v,u]),('J',ir[v,us])]:
            z=a.astype(float)
            ret[k].extend([z.mean((1,2)), z.std((1,2)),z[:,3:6,3:6].mean((1,2))-z.mean((1,2))])
            for axis in [1,2]:
                dx=np.abs(np.diff(z,axis=axis))
                ret[k].extend([dx.mean((1,2)),dx.std((1,2))])
        for k,a in [('D',d[v,u]),('S',d[v,us])]:
            a=a.reshape(len(xy),81)
            m=a>0
            n=m.sum(1)
            if k=='D':
                ret['M'].extend([n,m.reshape(-1,9,9)[:,3:6,3:6].sum((1,2))])
            # Empty support encoded explicitly by zero, distinct from positive codes.
            s=np.where(m,a,65535).astype(int)
            s.sort(axis=1)
            for q in [.2,.5,.8]:
                ret[k].append(np.where(n>0,s[np.arange(len(xy)),(q*(n-1)).astype(int)],0))
    return {k:np.column_stack(ls).astype(np.float32) for k,ls in ret.items()}


def extract(mode):
    start=time.monotonic()
    files = train if mode=='train' else val
    bank = getbank() if mode=='blind' else None
    out={}
    for i,p in enumerate(files):
        if bank is not None:
            rows=np.asarray([r[:3] for r in sorted(bank[p.stem],key=lambda r:-r[-1])[:100]])
        else:
            rows=np.asarray([[b.category,*b.xywh] for b in labels(p)])
        if rows.size:
            f=samples(p,rows)
            f['img']=np.full(len(rows),i)
            if bank is None:
                f['wh']=rows[:,3:5]*size
            for k,v in f.items():
                out.setdefault(k,[]).append(v)
        if (i+1)%200==0:
            print(mode,i+1,round(time.monotonic()-start,2))
    a={k:np.concatenate(ls) for k,ls in out.items()}
    np.savez(HERE/(mode+'.npz'), **a)
    print(mode,len(a['img']),round(time.monotonic()-start,2),time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        assert mode in ('train','blind','oracle')
        extract(mode)
