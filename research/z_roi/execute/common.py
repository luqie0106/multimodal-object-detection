"""Frozen Z-ROI geometry, paths and identity."""
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
RR=ROOT/'runs/research'
Q=RR/'native-q-20261216a'
FA=RR/'c3r-20261214a'
OLD=RR/'rf2-a-to-f-20261216a'
UP=RR/'ecdet_x_migration_20261209/source-guarded-04/ecdetseg'
RGB=ROOT/'datasets/Train2000/visible'
B=FA/'B.json'
PRIOR=RR/'r19-lf-e0-20261215a/inputs'
PROTOCOL='1db42c4fa7ae962f2d603989d48d29d66d682b10'
ENGINE=ROOT/'.r45-envs/ltdetr/bin/python'
ORIGINAL_ID='z-roi-b700-20261216a'
ID=ORIGINAL_ID+'-resume'
FIRST=RR/ORIGINAL_ID
APPROVAL='Sentinel_0ff176e216e48191a999ff9c6912fedc'
FIRST_COMPLETE_SHA='e03eb30d1e5d4d23df148f5b0427ea63f16669f29e307a9b61315d33f5feb83e'
ORIGINAL_BUDGET=dict(wall_s=1800,gpu_s=900,cpu_s=1440,memory=8<<30,reserved=4<<30,disk=1<<30)
# Charge the slightly larger systemd CPU/wall readings, not merely the in-process subtotal.
# Original GPU hold is the real measured value; disk is charged for both independent directories.
OFFSET=dict(wall_s=6.849,gpu_s=2.534965288010426,cpu_s=5.229,disk=491520)
BUDGET={k:v-OFFSET.get(k,0) for k,v in ORIGINAL_BUDGET.items()}
ARMS=('F0','K','Z')
CK=FA/'fa/final.pth'
HASHES={
    CK:'4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748',
    B:'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a',
    PRIOR/'B.json':'75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc',
    RR/'r20-lgf-20261215a/R/B.json.gz':'a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7',
    RR/'r20-lgf-20261215a/D/B.json.gz':'51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0',
    OLD/'base.pkl':'3087f9271087fb563f889b8d971fdf484acf441b9d319fc7b16e77ab2223c046',
    Q/'B-images.json':'45cbd2f2ce9df47fb70ff6c2585c2a02413b974143d9513eaa8062d59d8b4492',
    Q/'native.json.gz':'72e155b3b41dd44c52cb70d06d1aa67e75f7d1a323ed8a530ad63f92ae02aa80',
    Q/'queries.npz':'0b82c616bfae5c4ee53727068fd8bfaa7170576a6dbb3148266fcf04f483f54d',
    Q/'src/score.py':'911010e8444888372f3fc680d5651cebab50935668b12193e14ebebb76e15acf',
    UP/'engine/edgecrafter/decoder.py':'78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef',
    UP/'engine/edgecrafter/utils.py':'aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929',
    FA/'src/quality.py':'e0fe08342f8d003f829467f6de753d593bf4025f4209834af81711a621822f68',
    FA/'split.json':'d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3',
    FA/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml':'463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def stamp(p):
    st=p.stat()
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]


def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f: return json.load(f)


def write(p,data):
    t=p.with_suffix('.tmp')
    with (gzip.open(t,'wt',compresslevel=1) if p.suffix=='.gz' else t.open('w')) as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':') if p.suffix=='.gz' else None,
                  indent=None if p.suffix=='.gz' else 2)
        f.write('\n')
    t.replace(p)


def windows(w,h,xywh):
    cx,cy,aw,ah=xywh
    cw,ch=math.ceil(.625*w),math.ceil(.625*h)
    corners=((0,0),(w-cw,0),(0,h-ch),(w-cw,h-ch))
    x,y=min(corners,key=lambda q:((2*q[0]+cw-2*w*cx)**2/w**2+(2*q[1]+ch-2*h*cy)**2/h**2))
    k=(x,y,x+cw,y+ch)
    a=min(.75,max(.375,6*max(aw,ah)))
    cw,ch=math.ceil(a*w),math.ceil(a*h)
    x=min(w-cw,max(0,math.floor(w*cx-cw/2)))
    y=min(h-ch,max(0,math.floor(h*cy-ch/2)))
    z=(x,y,x+cw,y+ch)
    for x,y,u,v in (k,z):
        e=1e-8
        assert 0<=x<u<=w and 0<=y<v<=h
        assert x-e<=w*(cx-aw/2)<=w*(cx+aw/2)<=u+e
        assert y-e<=h*(cy-ah/2)<=h*(cy+ah/2)<=v+e
    return {'K':k,'Z':z}


def convert(w,h,win,k,px,p):
    """Returns globally mapped clipped row even if subsequently rejected by local filter."""
    x,y,u,v=win; cw,ch=u-x,v-y
    assert all(math.isfinite(x) for x in (*px,p)) and 0<=p<=1 and 0<=k<12
    a,b,c,d=px
    a,c=[max(0.,min(cw,j)) for j in (a,c)]
    b,d=[max(0.,min(ch,j)) for j in (b,d)]
    if not (c>a and d>b): return None,'degenerate'
    row=[k,(a+c+2*x)/(2*w),(b+d+2*y)/(2*h),(c-a)/w,(d-b)/h,p]
    wx,hy=8*cw/1024,8*ch/1024
    if ((x>0 and a<=wx) or (u<w and cw-c<=wx) or
        (y>0 and b<=hy) or (v<h and ch-d<=hy)): return row,'artificial_edge'
    if c-a>.60*cw or d-b>.60*ch: return row,'span'
    return row,'kept'
