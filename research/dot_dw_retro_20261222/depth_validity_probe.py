"""B700 frozen geometric falsification: depth-observability holes/islands, not depth values."""
import collections,hashlib,json,os,sys,time
from pathlib import Path
import cv2 as cv
import numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']==''
cv.setNumThreads(1)
R=Path.cwd();O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source'));import census,train_ledger
B=census.load('B'); S=census.load('S')['scene_groups']
train=json.loads((R/'runs/data/mmd-r11-coco/train.json').read_bytes())
le,_=train_ledger.ledger(census,train)
anno=collections.defaultdict(list)
for a in B['annotations']:
    if not a['iscrowd']:anno[a['image_id']].append(a)
DEP=R/'datasets/Train2000/depth'
ARMS=('holes','support_islands'); CONTROLS=('aligned','mirror_x','translated_half_x')
THRS=(.50,.75,.85,.90,.95)
t=time.monotonic();res=[];frames=[]
def make(binary):
    H,W=binary.shape
    n,lab,st,ctr=cv.connectedComponentsWithStats(binary.astype('uint8'),8)
    out=[]
    for x,y,w,h,area in st[1:]:
        if x<1 or y<1 or x+w>=W or y+h>=H:continue
        if not(2<=w<=64 and 2<=h<=64 and 4<=area<=4096):continue
        # Fixed occupancy measures confidence; don't tune against any labels.
        out.append((float(area/(w*h)),x,y,x+w,y+h))
    out.sort(key=lambda z:-z[0])
    return np.asarray([q[1:] for q in out[:100]],dtype=np.float64).reshape(-1,4)
def mod(v,w,k):
    z=v.copy()
    if k=='mirror_x':z[:,[0,2]]=w-z[:,[2,0]]
    if k=='translated_half_x':
        width=z[:,2]-z[:,0];z[:,0]=(z[:,0]+w/2)%(w-width);z[:,2]=z[:,0]+width
    return z
def key(z):return (z['category_id'],*np.around(z['bbox'],4))
for it,im in enumerate(B['images']):
    n=im['file_name']; stem=Path(n).stem; l=le[stem]
    old={key(l['annotations'][j]) for j in l['hard_indices']}
    a=anno[im['id']];gw,gh=im['width'],im['height']
    W,H=round(512*gw/max(gh,gw)),round(512*gh/max(gh,gw))
    pp=np.asarray([z['bbox'] for z in a],dtype=np.float64).reshape(-1,4)
    pp[:,2:]+=pp[:,:2];pp*=np.array([W/gw,H/gh]*2)
    x=cv.imread(str(DEP/n),-1)
    native=x is not None and x.dtype==np.uint16 and x.ndim==2
    if native:
        # Use only binary acquired/not-acquired support, not ordinal/range gradients.
        zero=cv.resize((x==0).astype(np.float32),(W,H),interpolation=cv.INTER_AREA)>=.5
        bs={'holes':make(zero),'support_islands':make(~zero)}
    else:bs={k:np.zeros((0,4),float) for k in ARMS}
    obs={}
    for k,v in bs.items():
        zs=[]
        for c in CONTROLS:
            b=mod(v,W,c);zs.append(census.iou(pp,b).max(1) if len(pp) and len(b) else np.zeros(len(pp)))
        obs[k]=np.stack(zs,axis=1)
    uni=np.maximum(obs['holes'],obs['support_islands'])
    for i,z in enumerate(a):
        res.append((str(S[stem]),int(z['category_id']),key(z) in old,bool(native),{k:v[i] for k,v in obs.items()}|{'union_offsets':uni[i]}))
    frames.append(dict(native=native,holes=len(bs['holes']),support_islands=len(bs['support_islands'])))
need=len(res)==5296 and sum(r[2] for r in res)==169 and len(frames)==700
assert need
def subset(z):
    out=dict(GT=len(z),native_GT=sum(r[3] for r in z),scenes=len({r[0] for r in z}),arms={})
    if not z:return out
    for arm in (*ARMS,'union_offsets'):
        mats=np.stack([r[-1][arm] for r in z])
        tab={}
        for th in THRS:
            a=mats>=th;wins=a[:,0]&~a[:,1]&~a[:,2]
            tab[str(th)]=dict(count=dict(zip(CONTROLS,a.sum(0).tolist())),aligned_beats_both=int(wins.sum()),
                   aligned_only_scenes=len({z[i][0] for i in np.flatnonzero(wins)}),
                   aligned_only_classes=dict(collections.Counter(int(z[i][1]) for i in np.flatnonzero(wins))))
        out['arms'][arm]=tab
    return out
out=dict(outcome='DEPTH_BINARY_OBSERVABILITY_COMPONENTS_B700',classification=None,rule='Fixed zero/nonzero native uint16 only; bounded closed components on original aspect 512-grid, shapes frozen; no ranges or pixels in model. Mirror and half-width translated control preserve component shapes and counts.',image_count=len(frames),native_images=sum(x['native'] for x in frames),
    proposals={k:sum(x[k] for x in frames) for k in ARMS},subsets={'all':subset(res),'historic_169_missing':subset([r for r in res if r[2]])},
    seconds=time.monotonic()-t,no_gpu=True,no_test1000=True)
p=O/'depth-validity-probe.json'
with p.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
print(p,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
